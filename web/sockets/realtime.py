"""Canal de comunicación en tiempo real para frontend educativo.

Este módulo actúa como puente entre Flask y el cliente web usando Socket.IO.
No realiza matemática pesada; solamente coordina eventos y serializa datos.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from threading import Lock
from typing import Any, Dict, Optional

import numpy as np
from flask import current_app, request
from flask_socketio import SocketIO, emit

from training.trainer import Trainer
from neural_network.debug_logger import DebugLogger
from visualization.step_by_step_mode import StepByStepMode
from visualization.loss_graph import LossGraph
from visualization.weight_visualizer import WeightVisualizer


# Setup logging for debugging
logger = logging.getLogger(__name__)

# Instancia global pedida en requerimientos.
from config import Config

# SocketIO Configuration with proper async_mode and error handling
socketio = SocketIO(
    cors_allowed_origins=Config.SOCKET_CORS_ALLOWED_ORIGINS,
    # Use threading async mode with eventlet worker threads
    async_mode="threading",
    # Enable cross-origin requests for real-time communication
    ping_timeout=60,
    ping_interval=25,
    # Disable verbose logging for production, enable for debugging
    logger=False,
    engineio_logger=False
)

# Estado interno compartido para coordinar entrenamiento y control remoto.
# Protegido con Lock para thread-safety
_state: Dict[str, Any] = {
	"training_running": False,
	"training_paused": False,
	"stop_requested": False,
	"thread": None,
	"current_epoch": 0,
	"current_iteration": 0,
	"loss": None,
	"accuracy": None,
	"start_time": None,
	"last_camera_frame": None,
}

# Thread-safe lock for state mutations
_state_lock = Lock()


def serialize_numpy(value: Any) -> Any:
	"""Convierte arrays/scalars NumPy a tipos JSON-serializables."""
	if isinstance(value, np.ndarray):
		return value.tolist()
	if isinstance(value, (np.floating, np.float32, np.float64)):
		return float(value)
	if isinstance(value, (np.integer, np.int32, np.int64)):
		return int(value)
	if isinstance(value, (np.bool_,)):
		return bool(value)
	if isinstance(value, dict):
		return {k: serialize_numpy(v) for k, v in value.items()}
	if isinstance(value, (list, tuple)):
		return [serialize_numpy(v) for v in value]
	return value


def safe_json(payload: Dict[str, Any]) -> Dict[str, Any]:
	"""Normaliza payload JSON evitando objetos no serializables."""
	cleaned = serialize_numpy(payload)
	return json.loads(json.dumps(cleaned, ensure_ascii=False))


def matrix_preview(matrix: Any, rows: int = 5, cols: int = 5) -> Any:
	"""Devuelve una vista parcial (top-left) de una matriz para streaming."""
	if matrix is None:
		return None
	arr = np.asarray(matrix)
	if arr.ndim == 1:
		return arr[:rows].tolist()
	if arr.ndim == 2:
		return arr[:rows, :cols].tolist()
	return arr.reshape(-1)[: rows * cols].tolist()


def _active_app_extensions() -> Dict[str, Any]:
	return getattr(current_app, "extensions", {})


def is_stop_requested() -> bool:
	"""Thread-safe check if training stop was requested."""
	with _state_lock:
		return _state.get("stop_requested", False)


def set_stop_requested(value: bool) -> None:
	"""Thread-safe set stop request flag."""
	with _state_lock:
		_state["stop_requested"] = value
		if value:
			logger.info("[SocketIO] Stop training requested")


def emit_training_progress(epoch: int, iteration: int, loss: Optional[float], accuracy: Optional[float]) -> None:
	"""Emite progreso de entrenamiento al frontend."""
	payload = safe_json(
		{
			"epoch": epoch,
			"iteration": iteration,
			"loss": loss,
			"accuracy": accuracy,
		}
	)
	socketio.emit("training_progress", payload)


def emit_loss_update(epoch: int, loss: Optional[float]) -> None:
	"""Emite actualización puntual de loss."""
	socketio.emit("loss_update", safe_json({"epoch": epoch, "loss": loss}))


def emit_prediction(predicted_digit: int, probabilities: Any) -> None:
	"""Emite resultado de predicción en tiempo real."""
	socketio.emit(
		"prediction_result",
		safe_json({"predicted_digit": predicted_digit, "probabilities": probabilities}),
	)


def emit_debug_step(
	step_name: str,
	input_values: Any = None,
	hidden_activations: Any = None,
	output_values: Any = None,
	softmax_values: Any = None,
	loss: Optional[float] = None,
	delta_output: Any = None,
	delta_hidden: Any = None,
	updated_weights_sample: Any = None,
) -> None:
	"""Emite cálculo intermedio para modo educativo paso a paso."""
	socketio.emit(
		"debug_step",
		safe_json(
			{
				"step_name": step_name,
				"input_values": input_values,
				"hidden_activations": hidden_activations,
				"output_values": output_values,
				"softmax": softmax_values,
				"loss": loss,
				"delta_output": delta_output,
				"delta_hidden": delta_hidden,
				"updated_weights_sample": updated_weights_sample,
			}
		),
	)


def emit_weight_visualization(weights: Dict[str, Any]) -> None:
	"""Envía resumen de pesos para visualización dinámica."""
	payload = {
		"W_input_hidden_preview": matrix_preview(weights.get("W_input_hidden")),
		"W_hidden_output_preview": matrix_preview(weights.get("W_hidden_output")),
		"b_hidden_preview": matrix_preview(weights.get("b_hidden")),
		"b_output_preview": matrix_preview(weights.get("b_output")),
	}
	socketio.emit("weights_update", safe_json(payload))


def emit_network_state(network: Any, cache: Optional[Dict[str, Any]] = None) -> None:
	"""Emite estado de red (activaciones + intensidad de conexiones)."""
	weights = network.get_weights() if hasattr(network, "get_weights") else {}
	cache = cache or {}

	def _intensity(mat: Any) -> Optional[float]:
		if mat is None:
			return None
		arr = np.asarray(mat)
		return float(np.mean(np.abs(arr))) if arr.size else 0.0

	socketio.emit(
		"network_state",
		safe_json(
			{
				"activations": {
					"a_hidden": serialize_numpy(cache.get("a_hidden") or cache.get("A1")),
					"a_output": serialize_numpy(cache.get("a_output") or cache.get("A2")),
				},
				"connections": {
					"input_hidden": matrix_preview(weights.get("W_input_hidden")),
					"hidden_output": matrix_preview(weights.get("W_hidden_output")),
				},
				"weight_intensity": {
					"input_hidden": _intensity(weights.get("W_input_hidden")),
					"hidden_output": _intensity(weights.get("W_hidden_output")),
				},
			}
		),
	)


def emit_debug_log(message: str, payload: Optional[Dict[str, Any]] = None) -> None:
	"""Emite log de depuración para panel educativo del frontend."""
	socketio.emit("debug_log", safe_json({"message": message, "payload": payload or {}}))


class _SocketTrainingBridge:
	"""Adaptador ligero para enganchar `Trainer` y emitir eventos SocketIO."""

	def __init__(self, app_obj) -> None:
		self.app_obj = app_obj

	def on_batch_end(self, epoch: int, batch_idx: int, loss: float, accuracy: float, show: bool = False):
		del show
		_state["current_epoch"] = int(epoch)
		_state["current_iteration"] = int(batch_idx)
		_state["loss"] = float(loss)
		_state["accuracy"] = float(accuracy)

		emit_training_progress(epoch, batch_idx, loss, accuracy)
		emit_loss_update(epoch, loss)

		# Emitir paso educativo básico durante entrenamiento.
		emit_debug_step(
			step_name="batch_end",
			loss=loss,
			updated_weights_sample=matrix_preview(self.app_obj.extensions.get("neural_network").get_weights().get("W_hidden_output"))
			if self.app_obj.extensions.get("neural_network") is not None
			else None,
		)

	def on_epoch_end(self, epoch: int, show: bool = False, save: bool = True, file_format: str = "png"):
		del show, save, file_format
		trainer = self.app_obj.extensions.get("active_trainer") or self.app_obj.extensions.get("trainer")
		latest = trainer.history.get_latest_metrics() if trainer is not None and hasattr(trainer, "history") else {}
		emit_training_progress(
			epoch=int(epoch),
			iteration=int(latest.get("iteration") or _state.get("current_iteration", 0)),
			loss=latest.get("loss"),
			accuracy=latest.get("accuracy"),
		)


def _build_trainer(app_obj, epochs: int, learning_rate: float, batch_size: int, debug_mode: bool):
	network = app_obj.extensions.get("neural_network")
	# Prefer the dataset loaded by upload-dataset; avoid stale bootstrap trainers.
	dataset = app_obj.extensions.get("training_dataset")
	if dataset is None:
		base_trainer = app_obj.extensions.get("active_trainer") or app_obj.extensions.get("trainer")
		dataset = getattr(base_trainer, "dataset", None)
	if dataset is None:
		raise ValueError("No hay dataset disponible para entrenamiento")

	try:
		x_dbg = dataset.get("X_train") if isinstance(dataset, dict) else dataset[0]
		y_dbg = dataset.get("Y_train") if isinstance(dataset, dict) else dataset[1]
		print("===== SOCKETS TRAINER DATASET DEBUG =====")
		print("X_train shape:", getattr(np.asarray(x_dbg), "shape", None))
		print("Y_train shape:", getattr(np.asarray(y_dbg), "shape", None))
	except Exception as e:
		print("Sockets trainer dataset debug error:", e)

	trainer = Trainer(
		network=network,
		dataset=dataset,
		learning_rate=learning_rate,
		epochs=epochs,
		batch_size=batch_size,
		debug=debug_mode,
		log_dir=str(app_obj.config.get("LOGS_FOLDER", "logs")),
		export_dir=str(app_obj.config.get("EXPORTS_FOLDER", "exports")),
	)

	# Integración con visualización: puente mínimo + visualizadores existentes.
	bridge = _SocketTrainingBridge(app_obj)
	trainer.step_by_step_mode = bridge
	trainer.loss_graph = bridge
	trainer.weight_visualizer = bridge

	app_obj.extensions["active_trainer"] = trainer
	return trainer


def _training_worker(app_obj, epochs: int, learning_rate: float, batch_size: int, debug_mode: bool) -> None:
	"""Training worker thread that respects stop requests."""
	with app_obj.app_context():
		try:
			with _state_lock:
				_state["training_running"] = True
				_state["stop_requested"] = False
				_state["start_time"] = time.time()

			logger.info(f"[SocketIO] Starting training: epochs={epochs}, lr={learning_rate}, batch_size={batch_size}")

			emit_debug_log("Entrenamiento iniciado", {
				"epochs": epochs,
				"learning_rate": learning_rate,
				"batch_size": batch_size,
				"debug_mode": debug_mode,
			})
			socketio.emit("training_state", {"status": "started", "timestamp": time.time()})

			trainer = _build_trainer(app_obj, epochs, learning_rate, batch_size, debug_mode)

			# Store stop checker in trainer for it to respect
			trainer.stop_requested_fn = is_stop_requested

			logger.info("[SocketIO] Starting trainer.train()")
			trainer.train()

			# Check if training was stopped vs completed
			if is_stop_requested():
				logger.info("[SocketIO] Training stopped by user request")
				emit_debug_log("Entrenamiento detenido por usuario", {})
				socketio.emit("training_state", {"status": "stopped", "timestamp": time.time()})
			else:
				logger.info("[SocketIO] Training completed normally")

			# Emit final weight visualization
			network = app_obj.extensions.get("neural_network")
			if network is not None and hasattr(network, "get_weights"):
				emit_weight_visualization(network.get_weights())

			socketio.emit("training_state", {"status": "completed", "timestamp": time.time()})
			emit_debug_log("Entrenamiento completado")
		except Exception as exc:
			logger.exception(f"[SocketIO] Error durante entrenamiento: {exc}")
			emit_debug_log("Error en entrenamiento", {"error": str(exc)})
			socketio.emit("training_state", {"status": "error", "message": str(exc), "timestamp": time.time()})
		finally:
			with _state_lock:
				_state["training_running"] = False
				_state["stop_requested"] = False
			logger.info("[SocketIO] Training worker finished")


def init_socketio(app):
	"""Inicializa la instancia global `socketio` con la app Flask."""
	socketio.init_app(app)
	register_realtime_events(socketio)
	return socketio


def register_realtime_events(sio: Optional[SocketIO] = None):
	"""Registra eventos Socket.IO (idempotente)."""
	sio = sio or socketio
	if getattr(sio, "_edu_handlers_registered", False):
		return sio
	setattr(sio, "_edu_handlers_registered", True)

	@sio.on("connect")
	def _on_connect():
		print(f"[socketio] Cliente conectado: sid={request.sid}")
		emit("welcome", {"message": "Cliente conectado correctamente"})

	@sio.on("disconnect")
	def _on_disconnect():
		print(f"[socketio] Cliente desconectado: sid={request.sid}")

	@sio.on("start_training")
	def _on_start_training(data):
		try:
			payload = data or {}
			epochs = int(payload.get("epochs", current_app.config.get("EPOCHS", 100)))
			learning_rate = float(payload.get("learning_rate", current_app.config.get("LEARNING_RATE", 0.01)))
			batch_size = int(payload.get("batch_size", current_app.config.get("BATCH_SIZE", 32)))
			debug_mode = bool(payload.get("debug_mode", False))

			if _state["training_running"]:
				emit("training_state", {"status": "already_running"})
				return

			app_obj = current_app._get_current_object()
			t = threading.Thread(
				target=_training_worker,
				args=(app_obj, epochs, learning_rate, batch_size, debug_mode),
				daemon=True,
			)
			_state["thread"] = t
			t.start()

			emit("training_state", {"status": "starting"})
		except Exception as exc:
			emit("training_state", {"status": "error", "message": str(exc)})

	@sio.on("predict_digit")
	def _on_predict_digit(data):
		"""Predicción en tiempo real desde vector ya procesado en frontend."""
		try:
			payload = data or {}
			vector = payload.get("image_vector") or payload.get("vector")
			if vector is None:
				emit("prediction_result", {"error": "image_vector requerido"})
				return

			network = current_app.extensions.get("neural_network")
			if network is None:
				emit("prediction_result", {"error": "red no disponible"})
				return

			x = np.asarray(vector, dtype=float)
			if x.ndim == 1:
				x = x.reshape(-1, 1)

			probs, cache = network.forward_pass(x)
			pred = int(np.argmax(probs[:, 0])) if probs.ndim == 2 else int(np.argmax(probs))
			prob_list = probs[:, 0].tolist() if probs.ndim == 2 else probs.tolist()

			emit_prediction(pred, prob_list)
			emit(
				"prediction_activations",
				safe_json(
					{
						"a_hidden": serialize_numpy(cache.get("a_hidden") or cache.get("A1")),
						"a_output": serialize_numpy(cache.get("a_output") or cache.get("A2") or probs),
					}
				),
			)
		except Exception as exc:
			emit("prediction_result", {"error": str(exc)})

	@sio.on("camera_frame")
	def _on_camera_frame(data):
		"""Recibe frame base64 desde cámara y confirma recepción."""
		payload = data or {}
		frame_b64 = payload.get("frame")
		_state["last_camera_frame"] = frame_b64
		emit("camera_ack", {"received": bool(frame_b64), "timestamp": time.time()})

	@sio.on("next_step")
	def _on_next_step():
		try:
			mode = current_app.extensions.get("debug_step_mode") or current_app.extensions.get("step_by_step_mode")
			if mode is not None and hasattr(mode, "next_step"):
				step = mode.next_step()
				emit("step_update", safe_json({"status": "ok", "step": serialize_numpy(getattr(step, "result", step))}))
			else:
				emit("step_update", {"status": "unavailable"})
		except Exception as exc:
			emit("step_update", {"status": "error", "message": str(exc)})

	@sio.on("previous_step")
	def _on_previous_step():
		try:
			mode = current_app.extensions.get("debug_step_mode") or current_app.extensions.get("step_by_step_mode")
			if mode is not None and hasattr(mode, "previous_step"):
				step = mode.previous_step()
				emit("step_update", safe_json({"status": "ok", "step": serialize_numpy(getattr(step, "result", step))}))
			else:
				emit("step_update", {"status": "unavailable"})
		except Exception as exc:
			emit("step_update", {"status": "error", "message": str(exc)})

	@sio.on("pause_training")
	def _on_pause_training():
		with _state_lock:
			_state["training_paused"] = True
		logger.info("[SocketIO] Training paused")
		emit("training_state", {"status": "paused", "timestamp": time.time()})

	@sio.on("resume_training")
	def _on_resume_training():
		with _state_lock:
			_state["training_paused"] = False
		logger.info("[SocketIO] Training resumed")
		emit("training_state", {"status": "resumed", "timestamp": time.time()})

	@sio.on("stop_training")
	def _on_stop_training():
		"""Solicitud de parada de entrenamiento via SocketIO."""
		try:
			logger.info("[SocketIO] Stop training event received")

			if not _state.get("training_running", False):
				logger.warning("[SocketIO] Training not running, ignoring stop request")
				emit("training_state", {"status": "not_running", "timestamp": time.time()})
				return

			# Set stop flag
			set_stop_requested(True)

			# Send immediate acknowledgement
			emit("training_state", {"status": "stopping", "timestamp": time.time()})
			emit_debug_log("Deteniendo entrenamiento...", {})

			logger.info("[SocketIO] Stop request set, waiting for trainer to respond")

			# Wait briefly for training to actually stop
			training_thread = _state.get("thread")
			if training_thread and training_thread.is_alive():
				training_thread.join(timeout=5.0)
				if training_thread.is_alive():
					logger.warning("[SocketIO] Training thread did not stop within timeout")

		except Exception as exc:
			logger.exception(f"[SocketIO] Error handling stop_training: {exc}")
			emit("training_state", {"status": "error", "message": str(exc), "timestamp": time.time()})

	return sio

