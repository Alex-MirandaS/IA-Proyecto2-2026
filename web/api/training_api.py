"""API REST para controlar el entrenamiento desde el frontend.

Este módulo expone endpoints JSON para iniciar, detener y supervisar
el proceso de entrenamiento. Intenta integrarse con las instancias
globales disponibles en `current_app.extensions` (creadas por `app.py`).

Notas:
- El entrenamiento se ejecuta en un hilo en segundo plano para no bloquear
  el servidor HTTP. Parar el entrenamiento es best-effort si el `Trainer`
  no implementa una API de interrupción explícita.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from flask import Blueprint, current_app, jsonify, request

try:
    from training.trainer import Trainer
    from training.training_history import TrainingHistory
    from neural_network.network import NeuralNetwork
    from neural_network.metrics import Metrics
    from neural_network.debug_logger import DebugLogger
    from visualization.loss_graph import LossGraph
    from visualization.network_visualizer import NetworkVisualizer
    from utils.file_utils import (
        save_training_history,
        export_debug_step,
        save_matrix_to_txt,
        generate_timestamp,
    )
except Exception:
    # Fallback imports for development convenience
    from training.trainer import Trainer  # type: ignore
    from training.training_history import TrainingHistory  # type: ignore
    from neural_network.network import NeuralNetwork  # type: ignore
    from neural_network.metrics import Metrics  # type: ignore
    from neural_network.debug_logger import DebugLogger  # type: ignore
    from visualization.loss_graph import LossGraph  # type: ignore
    from visualization.network_visualizer import NetworkVisualizer  # type: ignore
    from utils.file_utils import (  # type: ignore
        save_training_history,
        export_debug_step,
        save_matrix_to_txt,
        generate_timestamp,
    )


training_api_bp = Blueprint("training_api", __name__)


def _json_ok(data: Dict[str, Any]) -> Any:
    return jsonify({"success": True, "data": data})


def _json_error(message: str, code: int = 400) -> Any:
    return jsonify({"success": False, "error": message}), code


def _get_active_trainer():
    """Recupera el Trainer activo desde `current_app.extensions` si existe."""
    return current_app.extensions.get("active_trainer") or current_app.extensions.get("trainer")


def _set_active_trainer(trainer: Trainer) -> None:
    current_app.extensions["active_trainer"] = trainer


def _get_network():
    return current_app.extensions.get("neural_network")


def _get_training_dataset():
    """Obtiene el dataset ya cargado por upload-dataset, si existe."""
    return current_app.extensions.get("training_dataset")


def _get_debug_mode():
    return current_app.extensions.get("step_by_step_mode") or current_app.extensions.get("debug_mode")


def _start_trainer_in_thread(trainer: Trainer) -> threading.Thread:
    """Inicia trainer en hilo seguro con contexto Flask."""

    app = current_app._get_current_object()

    def _target(app):
        with app.app_context():
            try:
                app.extensions["training_running"] = True
                app.extensions["training_start_time"] = time.time()

                trainer.train()

            except Exception as exc:
                app.logger.exception(f"Error durante entrenamiento: {exc}")

            finally:
                app.extensions["training_running"] = False
                app.extensions["training_end_time"] = time.time()

    t = threading.Thread(target=_target, args=(app,), daemon=True)

    app.extensions["training_thread"] = t
    t.start()

    return t

@training_api_bp.route("/start-training", methods=["POST"])
def start_training():
    """Inicia un proceso de entrenamiento en segundo plano.

    Parámetros esperados en JSON (opcional): epochs, learning_rate, batch_size, training_mode
    """
    try:
        payload = request.get_json(force=True) if request.is_json else {}
    except Exception:
        payload = {}

    epochs = int(payload.get("epochs", current_app.config.get("EPOCHS", 100)))
    learning_rate = float(payload.get("learning_rate", current_app.config.get("LEARNING_RATE", 0.01)))
    batch_size = int(payload.get("batch_size", current_app.config.get("BATCH_SIZE", 32)))
    training_mode = str(payload.get("training_mode", "fast"))

    # Prevent double-start
    if current_app.extensions.get("training_running"):
        return _json_error("Ya existe un entrenamiento en ejecución.", 409)

    try:
        # 1) Prefer the dataset loaded by /upload-dataset
        dataset = _get_training_dataset()

        # 2) Fallback to the active/bootstrap trainer only if the upload dataset is absent
        if dataset is None:
            base_trainer = _get_active_trainer()
            dataset = getattr(base_trainer, "dataset", None) if base_trainer is not None else None

        # 3) Last fallback: app-level bootstrap trainer
        if dataset is None:
            dataset = getattr(current_app.extensions.get("trainer"), "dataset", None)

        if dataset is None:
            return _json_error("No hay dataset disponible para entrenamiento.", 400)

        # Debug: show exact dataset shapes before Trainer is created
        try:
            x_dbg = dataset.get("X_train") if isinstance(dataset, dict) else dataset[0]
            y_dbg = dataset.get("Y_train") if isinstance(dataset, dict) else dataset[1]
            print("===== TRAINING API DATASET DEBUG =====")
            print("Dataset type:", type(dataset))
            print("X_train shape:", getattr(np.asarray(x_dbg), "shape", None))
            print("Y_train shape:", getattr(np.asarray(y_dbg), "shape", None))
        except Exception as e:
            print("Training API dataset debug error:", e)

        # Construir un Trainer nuevo con los parámetros solicitados para evitar mutar el existente.
        network = _get_network()
        trainer = Trainer(network, dataset, learning_rate, epochs, batch_size, debug=(training_mode != "fast"), log_dir=str(current_app.config.get("LOGS_FOLDER", "logs")), export_dir=str(current_app.config.get("EXPORTS_FOLDER", "exports")))

        # Registrar trainer activo y empezar en hilo
        _set_active_trainer(trainer)
        _start_trainer_in_thread(trainer)

        return _json_ok({"status": "started", "epochs": epochs, "learning_rate": learning_rate, "batch_size": batch_size})
    except Exception as exc:
        current_app.logger.exception("Fallo al iniciar el entrenamiento")
        return _json_error(f"Fallo al iniciar el entrenamiento: {exc}", 500)


@training_api_bp.route("/start", methods=["POST"])
def start_training_compat():
    """Alias compatible para frontend antiguo que llama /api/training/start o /training/start."""
    return start_training()


@training_api_bp.route("/stop-training", methods=["POST"])
def stop_training():
    """Solicitud para detener el entrenamiento en ejecución.

    Intenta detener a través de:
    1. Sistema SocketIO (si el entrenamiento corre en SocketIO worker thread)
    2. Variables compartidas de Flask extensions (fallback)
    """
    try:
        if not current_app.extensions.get("training_running"):
            print("[API] Training not running when stop requested")
            return _json_ok({"status": "not_running"})

        print("[API] Stop training request received, attempting to stop via SocketIO")

        # Try to stop via SocketIO first (preferred method)
        try:
            from web.sockets.realtime import set_stop_requested
            set_stop_requested(True)
            print("[API] Set stop flag via SocketIO")
        except ImportError:
            print("[API] SocketIO import failed, using fallback method")
            # Fallback: use Flask extensions
            current_app.extensions["training_stop_requested"] = True

        # Intentar un join corto para esperar al hilo
        thread = current_app.extensions.get("training_thread") or current_app.extensions.get("active_trainer_thread")
        if thread is not None and thread.is_alive():
            print(f"[API] Waiting for training thread to stop (timeout=3s)...")
            thread.join(timeout=3.0)
            if thread.is_alive():
                print("[API] WARNING: Training thread did not stop within timeout")
            else:
                print("[API] Training thread stopped successfully")

        # Check if training is still running
        running = current_app.extensions.get("training_running", False)
        if running:
            return _json_ok({
                "status": "stop_requested",
                "message": "Detención solicitada; el entrenamiento se debe detener en la próxima época o batch.",
                "still_running": True
            })

        print("[API] Training stopped successfully")
        return _json_ok({"status": "stopped", "still_running": False})
    except Exception as exc:
        current_app.logger.exception("Error al solicitar detención")
        print(f"[API] Exception during stop_training: {exc}")
        return _json_error(str(exc), 500)


@training_api_bp.route("/training-status", methods=["GET"])
def training_status():
    """Devuelve estado actual del entrenamiento.

    Campos: epoch actual, iteración actual, loss, accuracy, tiempo transcurrido, progreso
    """
    try:
        trainer = _get_active_trainer()
        if trainer is None:
            return _json_ok({"running": False})

        history = getattr(trainer, "history", None)
        latest = history.get_latest_metrics() if history is not None and hasattr(history, "get_latest_metrics") else {}

        start = current_app.extensions.get("training_start_time")
        elapsed = time.time() - start if start else None

        # progreso: fraction of epochs completed
        total_epochs = getattr(trainer, "epochs", None)
        current_epoch = latest.get("epoch") or 0
        progress = float(current_epoch) / float(total_epochs) if total_epochs else None

        payload = {
            "running": bool(current_app.extensions.get("training_running", False)),
            "epoch": int(current_epoch) if current_epoch is not None else None,
            "iteration": int(latest.get("iteration")) if latest.get("iteration") is not None else getattr(trainer, "global_iteration", None),
            "loss": float(latest.get("loss")) if latest.get("loss") is not None else None,
            "accuracy": float(latest.get("accuracy")) if latest.get("accuracy") is not None else None,
            "elapsed_seconds": float(elapsed) if elapsed is not None else None,
            "progress": float(progress) if progress is not None else None,
        }

        return _json_ok(payload)
    except Exception as exc:
        current_app.logger.exception("Error obteniendo estado de entrenamiento")
        return _json_error(str(exc), 500)


@training_api_bp.route("/status", methods=["GET"])
def training_status_compat():
    """Alias compatible para frontend antiguo que llama /api/training/status."""
    return training_status()


@training_api_bp.route("/training-history", methods=["GET"])
def training_history():
    """Devuelve el historial completo de entrenamiento (loss, accuracy, epochs)."""
    try:
        trainer = _get_active_trainer()
        if trainer is None or not hasattr(trainer, "history"):
            return _json_error("Trainer o historial no disponibles.", 404)

        history = trainer.history
        payload = {
            "epochs": list(getattr(history, "epoch_history", [])),
            "loss": list(getattr(history, "loss_history", [])),
            "accuracy": list(getattr(history, "accuracy_history", [])),
        }
        return _json_ok(payload)
    except Exception as exc:
        current_app.logger.exception("Error obteniendo historial")
        return _json_error(str(exc), 500)


@training_api_bp.route("/weights-preview", methods=["GET"])
def weights_preview():
    """Devuelve una vista representativa (sección) de los pesos actuales."""
    try:
        network = _get_network()
        if network is None or not hasattr(network, "get_weights"):
            return _json_error("Red no disponible.", 404)

        weights = network.get_weights() or {}

        def _slice_matrix(m):
            if m is None:
                return None
            arr = np.asarray(m)
            # devolver pequeña sección superior izquierda para preview
            r = min(5, arr.shape[0])
            c = min(5, arr.shape[1]) if arr.ndim == 2 else min(5, arr.shape[0])
            return arr[:r, :c].tolist() if arr.ndim == 2 else arr[:r].tolist()

        payload = {
            "W_input_hidden_preview": _slice_matrix(weights.get("W_input_hidden")),
            "W_hidden_output_preview": _slice_matrix(weights.get("W_hidden_output")),
        }
        return _json_ok(payload)
    except Exception as exc:
        current_app.logger.exception("Error generando vista de pesos")
        return _json_error(str(exc), 500)


@training_api_bp.route("/export-logs", methods=["GET"])
def export_logs():
    """Exporta logs, historial y matrices al directorio de `exports` con timestamp."""
    try:
        trainer = _get_active_trainer()
        network = _get_network()
        timestamp = generate_timestamp()
        export_dir = Path(current_app.config.get("EXPORTS_FOLDER", "exports"))
        export_dir.mkdir(parents=True, exist_ok=True)

        exported = {}

        if trainer is not None and hasattr(trainer, "history"):
            history_path = export_dir / f"training_history_{timestamp}.json"
            save_training_history = globals().get("save_training_history")
            try:
                # Use trainer.history.export_history if available
                if hasattr(trainer.history, "export_history"):
                    trainer.history.export_history(str(history_path))
                else:
                    save_training_history({"epoch": getattr(trainer.history, "epoch_history", []), "loss": getattr(trainer.history, "loss_history", []), "accuracy": getattr(trainer.history, "accuracy_history", [])}, str(history_path))
                exported["history"] = str(history_path)
            except Exception:
                exported["history_error"] = "failed"

        # Export a few weight matrices
        if network is not None and hasattr(network, "get_weights"):
            weights = network.get_weights()
            wdir = export_dir / f"weights_{timestamp}"
            wdir.mkdir(parents=True, exist_ok=True)
            try:
                for name, mat in (weights or {}).items():
                    if mat is None:
                        continue
                    path = wdir / f"{name}.txt"
                    save_matrix_to_txt(mat, str(path))
                exported["weights"] = str(wdir)
            except Exception:
                exported["weights_error"] = "failed"

        # Export a compact debug payload
        try:
            debug_payload = {"exported_at": timestamp, "notes": "export desde API"}
            debug_path = export_dir / f"debug_{timestamp}.json"
            export_debug_step(debug_payload, str(debug_path))
            exported["debug"] = str(debug_path)
        except Exception:
            exported["debug_error"] = "failed"

        return _json_ok({"exported": exported})
    except Exception as exc:
        current_app.logger.exception("Error exportando logs")
        return _json_error(str(exc), 500)


# -----------------------
# Educational step control
# -----------------------
@training_api_bp.route("/edu/pause", methods=["POST"])
def edu_pause():
    try:
        mode = _get_debug_mode()
        if mode is None:
            return _json_error("Modo educativo no disponible.", 404)
        if hasattr(mode, "pause"):
            mode.pause()
            return _json_ok({"status": "paused"})
        return _json_error("Modo educativo no expone `pause()`.", 400)
    except Exception as exc:
        current_app.logger.exception("Error pausando modo educativo")
        return _json_error(str(exc), 500)


@training_api_bp.route("/edu/resume", methods=["POST"])
def edu_resume():
    try:
        mode = _get_debug_mode()
        if mode is None:
            return _json_error("Modo educativo no disponible.", 404)
        if hasattr(mode, "play"):
            mode.play()
            return _json_ok({"status": "resumed"})
        return _json_error("Modo educativo no expone `play()`.", 400)
    except Exception as exc:
        current_app.logger.exception("Error reanudando modo educativo")
        return _json_error(str(exc), 500)


@training_api_bp.route("/edu/next-step", methods=["POST"])
def edu_next_step():
    try:
        mode = _get_debug_mode()
        if mode is None:
            return _json_error("Modo educativo no disponible.", 404)
        if hasattr(mode, "next_step"):
            mode.next_step()
            return _json_ok({"status": "next_step_executed"})
        return _json_error("Modo educativo no expone `next_step()`.", 400)
    except Exception as exc:
        current_app.logger.exception("Error ejecutando siguiente paso")
        return _json_error(str(exc), 500)


@training_api_bp.route("/edu/next-forward", methods=["POST"])
def edu_next_forward():
    try:
        mode = _get_debug_mode()
        if mode is None:
            return _json_error("Modo educativo no disponible.", 404)
        if hasattr(mode, "next_forward"):
            mode.next_forward()
            return _json_ok({"status": "next_forward_executed"})
        return _json_error("Modo educativo no expone `next_forward()`.", 400)
    except Exception as exc:
        current_app.logger.exception("Error ejecutando next_forward")
        return _json_error(str(exc), 500)


@training_api_bp.route("/edu/next-backprop", methods=["POST"])
def edu_next_backprop():
    try:
        mode = _get_debug_mode()
        if mode is None:
            return _json_error("Modo educativo no disponible.", 404)
        if hasattr(mode, "next_backprop"):
            mode.next_backprop()
            return _json_ok({"status": "next_backprop_executed"})
        return _json_error("Modo educativo no expone `next_backprop()`.", 400)
    except Exception as exc:
        current_app.logger.exception("Error ejecutando next_backprop")
        return _json_error(str(exc), 500)
