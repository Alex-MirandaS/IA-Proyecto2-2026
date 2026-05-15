"""
Rutas de visualización para la interfaz educativa de la red neuronal.

Este módulo no recalcula matemáticas. Solo toma datos ya generados por la
red neuronal, el trainer o los módulos de depuración, y los expone al
frontend en forma de vistas HTML y JSON.

Integraciones principales:
- visualization/network_visualizer.py
- visualization/weight_visualizer.py
- visualization/step_by_step_mode.py
- visualization/loss_graph.py
- neural_network/debug_logger.py
- web/api/debug_api.py
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from flask import Blueprint, current_app, jsonify, render_template, request

try:
	from visualization.network_visualizer import NetworkVisualizer
	from visualization.weight_visualizer import WeightVisualizer
	from visualization.step_by_step_mode import StepByStepMode
	from visualization.loss_graph import LossGraph
except Exception:
	from network_visualizer import NetworkVisualizer  # type: ignore
	from weight_visualizer import WeightVisualizer  # type: ignore
	from step_by_step_mode import StepByStepMode  # type: ignore
	from loss_graph import LossGraph  # type: ignore

try:
	from neural_network.debug_logger import DebugLogger
except Exception:
	from debug_logger import DebugLogger  # type: ignore


visualization_routes_bp = Blueprint("visualization_routes", __name__)


def _json_ok(data: Dict[str, Any]) -> Any:
	return jsonify({"success": True, "data": data})


def _json_error(message: str, code: int = 400) -> Any:
	return jsonify({"success": False, "error": message}), code


def _get_network():
	"""Obtiene la red neuronal compartida desde `current_app.extensions`."""
	return current_app.extensions.get("neural_network")


def _get_debug_logger() -> DebugLogger:
	"""Recupera el logger educativo reutilizado por debug_api.py."""
	logger = current_app.extensions.get("debug_logger")
	if logger is None:
		network = _get_network()
		logger = getattr(network, "logger", None)
	if logger is None:
		logger = DebugLogger(verbose=False)
	return logger


def _get_step_mode() -> Optional[StepByStepMode]:
	"""Recupera o crea el modo paso a paso educativo."""
	mode = current_app.extensions.get("debug_step_mode")
	if mode is not None:
		return mode

	network = _get_network()
	if network is None:
		return None

	try:
		mode = StepByStepMode(network=network, logger=_get_debug_logger(), interactive=False)
		current_app.extensions["debug_step_mode"] = mode
		return mode
	except Exception:
		return None


def _get_snapshot() -> Dict[str, Any]:
	"""
	Obtiene el snapshot educativo compartido por `web/api/debug_api.py`.

	Ese módulo guarda aquí forward/backward/step data para reutilizarla sin
	volver a ejecutar matemática.
	"""
	return current_app.extensions.setdefault("debug_snapshot", {})


def _emit_socket_event(event_name: str, payload: Dict[str, Any]) -> None:
	"""Emite eventos SocketIO si la capa realtime está disponible."""
	try:
		from web.sockets.realtime import socketio
	except Exception:
		try:
			from sockets.realtime import socketio  # type: ignore
		except Exception:
			return

	socketio.emit(event_name, payload)


def _to_list(value: Any):
	if value is None:
		return None
	return np.asarray(value).tolist()


def _first_non_none(*values: Any) -> Any:
	"""Devuelve el primer valor que no sea None sin evaluar su verdad booleana."""
	for value in values:
		if value is not None:
			return value
	return None


def _safe_shape(value: Any):
	try:
		return list(np.asarray(value).shape)
	except Exception:
		return None


def _network_structure_payload(network) -> Dict[str, Any]:
	"""Construye una vista estructural de capas, nodos y pesos."""
	weights = network.get_weights() if hasattr(network, "get_weights") else {}

	hidden_layer = getattr(network, "hidden_layer", None)
	output_layer = getattr(network, "output_layer", None)

	input_size = None
	hidden_size = None
	output_size = None

	if getattr(hidden_layer, "weights", None) is not None:
		hidden_size = int(np.asarray(hidden_layer.weights).shape[0])
		input_size = int(np.asarray(hidden_layer.weights).shape[1])
	if getattr(output_layer, "weights", None) is not None:
		output_size = int(np.asarray(output_layer.weights).shape[0])
		if hidden_size is None:
			hidden_size = int(np.asarray(output_layer.weights).shape[1])

	# Integración con visualizador: se usa para obtener metadatos de nodos.
	try:
		visualizer = current_app.extensions.get("network_visualizer")
		if visualizer is None and network is not None:
			visualizer = NetworkVisualizer(network, interactive=False)
			current_app.extensions["network_visualizer"] = visualizer
		layer_nodes = getattr(visualizer, "layer_nodes", {}) if visualizer is not None else {}
	except Exception:
		layer_nodes = {}

	return {
		"layers": {
			"input": {"name": "input", "size": input_size or 784},
			"hidden": {"name": "hidden", "size": hidden_size or 64},
			"output": {"name": "output", "size": output_size or 10},
		},
		"nodes": {
			"input": len(layer_nodes.get("input", [])) if isinstance(layer_nodes, dict) else (input_size or 784),
			"hidden": len(layer_nodes.get("hidden", [])) if isinstance(layer_nodes, dict) else (hidden_size or 64),
			"output": len(layer_nodes.get("output", [])) if isinstance(layer_nodes, dict) else (output_size or 10),
		},
		"weights": {
			"W_input_hidden_shape": _safe_shape(weights.get("W_input_hidden")),
			"W_hidden_output_shape": _safe_shape(weights.get("W_hidden_output")),
			"b_hidden_shape": _safe_shape(weights.get("b_hidden")),
			"b_output_shape": _safe_shape(weights.get("b_output")),
		},
	}


def _current_activations_payload() -> Dict[str, Any]:
	"""Recupera activaciones ya calculadas sin ejecutar forward pass nuevo."""
	network = _get_network()
	snapshot = _get_snapshot()

	forward_cache = snapshot.get("forward", {}) if isinstance(snapshot.get("forward", {}), dict) else {}
	if not forward_cache and network is not None and hasattr(network, "forward"):
		forward_cache = getattr(network.forward, "cache", {}) or {}

	activations = {
		"input": _to_list(_first_non_none(forward_cache.get("X"), forward_cache.get("input_values"), snapshot.get("X"))),
		"hidden": _to_list(_first_non_none(forward_cache.get("a_hidden"), forward_cache.get("A1"))),
		"output": _to_list(_first_non_none(forward_cache.get("a_output"), forward_cache.get("A2"))),
	}

	return {
		"activations": activations,
		"shapes": {k: _safe_shape(v) for k, v in activations.items()},
	}


def _current_step_payload(action: str = "current") -> Dict[str, Any]:
	"""
	Devuelve el estado del modo educativo paso a paso.

	Si existe `StepByStepMode`, se utiliza. Si no, se reutiliza el snapshot
	generado por `debug_api.py`.
	"""
	mode = _get_step_mode()
	snapshot = _get_snapshot()

	if mode is not None and getattr(mode, "steps", None):
		try:
			if action in {"next", "forward"}:
				step = mode.next_step()
			elif action in {"previous", "back"}:
				step = mode.previous_step()
			elif action == "reset":
				step = mode.reset()
			else:
				step = mode.current_step()

			if step is None:
				return {"step": None, "source": "step_mode"}

			payload = {
				"source": "step_mode",
				"current_step_index": getattr(mode, "current_step_index", 0),
				"total_steps": len(getattr(mode, "steps", [])),
				"step": {
					"name": getattr(step, "name", None),
					"operation": getattr(step, "operation", None),
					"formula": getattr(step, "formula", None),
					"note": getattr(step, "note", None),
					"matrices": {k: _to_list(v) for k, v in getattr(step, "matrices", {}).items()},
					"result": getattr(step, "result", None),
				},
			}
			snapshot["step_index"] = payload["current_step_index"]
			snapshot["step_sequence"] = getattr(mode, "steps", [])
			return payload
		except Exception:
			pass

	steps = snapshot.get("step_sequence") or []
	index = int(snapshot.get("step_index", 0)) if steps else 0

	if steps:
		if action == "reset":
			index = 0
		elif action in {"next", "forward"}:
			index = min(index + 1, len(steps) - 1)
		elif action in {"previous", "back"}:
			index = max(index - 1, 0)

		snapshot["step_index"] = index
		step = steps[index]

		if hasattr(step, "matrices"):
			matrices = {k: _to_list(v) for k, v in getattr(step, "matrices", {}).items()}
			step_payload = {
				"name": getattr(step, "name", None),
				"operation": getattr(step, "operation", None),
				"formula": getattr(step, "formula", None),
				"note": getattr(step, "note", None),
				"matrices": matrices,
				"result": getattr(step, "result", None),
			}
		else:
			step_payload = step

		return {
			"source": "debug_snapshot",
			"current_step_index": index,
			"total_steps": len(steps),
			"step": step_payload,
		}

	return {
		"source": "empty",
		"current_step_index": 0,
		"total_steps": 0,
		"step": None,
	}


@visualization_routes_bp.route("", methods=["GET"])
def visualization_page():
	"""
	GET 

	Renderiza la vista principal de visualización educativa.
	El frontend usa esta pantalla para mostrar arquitectura, pesos y estado
	general de la red neuronal.
	"""
	try:
		return render_template("visualization.html")
	except Exception as exc:
		current_app.logger.exception("Error renderizando visualization.html")
		return _json_error(f"Error al cargar visualización: {exc}", 500)


@visualization_routes_bp.route("/debug", methods=["GET"])
def visualization_debug_page():
	"""
	GET /debug

	Renderiza la vista de depuración educativa.
	Se apoya en debug_api.py y step_by_step_mode.py para mostrar el flujo
	conceptual de forward/backpropagation ya calculado por el backend.
	"""
	try:
		return render_template("debug.html")
	except Exception as exc:
		current_app.logger.exception("Error renderizando debug.html")
		return _json_error(f"Error al cargar depuración: {exc}", 500)


@visualization_routes_bp.route("/network", methods=["GET"])
def visualization_network():
	"""
	GET /network

	Devuelve la estructura de la red neuronal: capas, nodos y pesos.

	No se recalculan valores. Solo se describe el estado actual del modelo
	con base en la red ya cargada en memoria.
	"""
	try:
		network = _get_network()
		if network is None:
			return _json_error("Red neuronal no disponible.", 500)

		payload = _network_structure_payload(network)

		# Evento SocketIO para la vista de arquitectura.
		_emit_socket_event("weights", payload.get("weights", {}))

		return _json_ok(payload)
	except Exception as exc:
		current_app.logger.exception("Error obteniendo estructura de red")
		return _json_error(f"Error al obtener la red: {exc}", 500)


@visualization_routes_bp.route("/weights", methods=["GET"])
def visualization_weights():
	"""
	GET /weights

	Devuelve las matrices de pesos actuales de la red.

	Esta ruta se apoya en `WeightVisualizer` como integración visual, pero la
	información proviene directamente de la instancia de la red.
	"""
	try:
		network = _get_network()
		if network is None or not hasattr(network, "get_weights"):
			return _json_error("No hay pesos disponibles.", 500)

		weights = network.get_weights() or {}

		try:
			weight_visualizer = current_app.extensions.get("weight_visualizer")
			if weight_visualizer is None:
				weight_visualizer = WeightVisualizer(network, logger=_get_debug_logger(), interactive=False)
				current_app.extensions["weight_visualizer"] = weight_visualizer
		except Exception:
			weight_visualizer = None

		payload = {
			"weights": {k: _to_list(v) for k, v in weights.items()},
			"shapes": {k: _safe_shape(v) for k, v in weights.items()},
		}

		# Emitir actualización de pesos para el frontend en tiempo real.
		_emit_socket_event("weights", payload)
		return _json_ok(payload)
	except Exception as exc:
		current_app.logger.exception("Error obteniendo pesos")
		return _json_error(f"Error al obtener pesos: {exc}", 500)


@visualization_routes_bp.route("/activations", methods=["GET"])
def visualization_activations():
	"""
	GET /activations

	Devuelve las activaciones actuales ya calculadas por forward propagation.

	El endpoint toma datos de `debug_api.py` o de la caché del modelo para
	no volver a ejecutar la red.
	"""
	try:
		payload = _current_activations_payload()
		_emit_socket_event("activations", payload)
		return _json_ok(payload)
	except Exception as exc:
		current_app.logger.exception("Error obteniendo activaciones")
		return _json_error(f"Error al obtener activaciones: {exc}", 500)


@visualization_routes_bp.route("/step", methods=["GET"])
def visualization_step():
	"""
	GET /step

	Devuelve información paso a paso del forward/backpropagation.

	El contenido sale del modo educativo o del snapshot de debug_api.py. Esta
	ruta no hace nuevos cálculos; solo visualiza los ya preparados.
	"""
	try:
		action = (request.args.get("action") or "current").lower()
		payload = _current_step_payload(action=action)

		# Emitimos eventos diferenciados para frontend educativo.
		step = payload.get("step") or {}
		step_name = step.get("name") if isinstance(step, dict) else None
		operation = step.get("operation") if isinstance(step, dict) else None

		if isinstance(operation, str) and ("back" in operation.lower() or "gradient" in operation.lower() or "delta" in operation.lower()):
			_emit_socket_event("backward_step", payload)
		else:
			_emit_socket_event("forward_step", payload)

		return _json_ok(payload)
	except Exception as exc:
		current_app.logger.exception("Error obteniendo paso educativo")
		return _json_error(f"Error al obtener paso: {exc}", 500)


@visualization_routes_bp.route("/loss", methods=["GET"])
def visualization_loss():
	"""
	GET /loss

	Devuelve un resumen del historial de loss y accuracy usando LossGraph.

	Esto conecta la vista de visualización con el historial de entrenamiento
	sin volver a entrenar ni recalcular métricas.
	"""
	try:
		loss_graph = current_app.extensions.get("loss_graph")
		if loss_graph is None:
			loss_graph = LossGraph(interactive=False)
			current_app.extensions["loss_graph"] = loss_graph

		history = getattr(loss_graph, "history", None)
		payload = {
			"epochs": list(getattr(history, "epoch_history", [])) if history is not None else [],
			"loss": list(getattr(history, "loss_history", [])) if history is not None else [],
			"accuracy": list(getattr(history, "accuracy_history", [])) if history is not None else [],
		}
		return _json_ok(payload)
	except Exception as exc:
		current_app.logger.exception("Error obteniendo historial de visualización")
		return _json_error(f"Error al obtener loss history: {exc}", 500)

