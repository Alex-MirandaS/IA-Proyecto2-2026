"""API educativa para exponer las matemáticas internas de la red neuronal.

Este módulo está pensado para transparencia total: permite inspeccionar
forward propagation, backpropagation, historial de cálculos y un modo
paso a paso para fines didácticos.

La lógica numérica real sigue viviendo en los módulos del backend; aquí solo
se orquesta, se prepara la información y se serializa a JSON.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from flask import Blueprint, current_app, jsonify, request

try:
    from neural_network.debug_logger import DebugLogger
    from neural_network.forward import ForwardPropagation
    from neural_network.backpropagation import BackPropagation
    from neural_network.activations import Activations
    from neural_network.loss_functions import cross_entropy_loss
except Exception:
    from debug_logger import DebugLogger  # type: ignore
    from forward import ForwardPropagation  # type: ignore
    from backpropagation import BackPropagation  # type: ignore
    from activations import Activations  # type: ignore
    from loss_functions import cross_entropy_loss  # type: ignore

try:
    from visualization.step_by_step_mode import StepByStepMode
except Exception:
    StepByStepMode = None  # type: ignore


debug_api_bp = Blueprint("debug_api", __name__)


def _json_ok(data: Dict[str, Any]) -> Any:
    return jsonify({"success": True, "data": data})


def _json_error(message: str, code: int = 400) -> Any:
    return jsonify({"success": False, "error": message}), code


def _get_network():
    return current_app.extensions.get("neural_network")


def _get_debug_logger() -> DebugLogger:
    logger = current_app.extensions.get("debug_logger")
    if logger is None:
        logger = getattr(_get_network(), "logger", None)
    if logger is None:
        logger = DebugLogger(verbose=False)
    return logger


def _get_forward_helper():
    network = _get_network()
    helper = getattr(network, "forward", None)
    return helper if helper is not None else ForwardPropagation()


def _get_backprop_helper():
    network = _get_network()
    helper = getattr(network, "backprop", None)
    return helper if helper is not None else BackPropagation()


def _ensure_array(value: Any, name: str, min_ndim: int = 1) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim < min_ndim:
        raise ValueError(f"{name} must have at least {min_ndim} dimension(s)")
    return arr


def _ensure_matrix_orientation(arr: np.ndarray, target_rows: Optional[int] = None) -> np.ndarray:
    """Normaliza vectores de entrada/salida a formato class-first (features, batch)."""
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    if arr.ndim == 2:
        if target_rows is not None:
            if arr.shape[0] == target_rows:
                return arr
            if arr.shape[1] == target_rows:
                return arr.T
        if 1 in arr.shape:
            return arr.reshape(-1, 1)
        return arr
    raise ValueError("Only 1D or 2D arrays are supported")


def _shape_of(value: Any):
    try:
        return tuple(np.asarray(value).shape)
    except Exception:
        return None


def _to_nested_list(value: Any):
    if value is None:
        return None
    return np.asarray(value).tolist()


def _matrix_summary(value: Any) -> Dict[str, Any]:
    arr = np.asarray(value)
    return {
        "shape": list(arr.shape),
        "size": int(arr.size),
        "dtype": str(arr.dtype),
        "min": float(np.min(arr)) if arr.size else None,
        "max": float(np.max(arr)) if arr.size else None,
        "mean": float(np.mean(arr)) if arr.size else None,
        "std": float(np.std(arr)) if arr.size else None,
    }


def _get_step_mode():
    mode = current_app.extensions.get("debug_step_mode")
    if mode is not None:
        return mode

    network = _get_network()
    logger = _get_debug_logger()
    if StepByStepMode is None or network is None:
        return None

    mode = StepByStepMode(network=network, logger=logger, interactive=False)
    current_app.extensions["debug_step_mode"] = mode
    return mode


def _prepare_step_session(X: np.ndarray, Y: np.ndarray):
    mode = _get_step_mode()
    if mode is None:
        return None

    try:
        return mode.prepare_session(X, Y)
    except Exception:
        return None


def _current_debug_snapshot() -> Dict[str, Any]:
    return current_app.extensions.setdefault("debug_snapshot", {})


@debug_api_bp.route("/forward-debug", methods=["POST"])
def forward_debug():
    """Expone los cálculos del forward pass con nombres y dimensiones claras."""
    try:
        payload = request.get_json(force=True, silent=True) or {}
        X = payload.get("X")
        if X is None:
            return _json_error("Se requiere el campo JSON 'X'.", 400)

        Y = payload.get("Y")

        X_arr = _ensure_array(X, "X")
        network = _get_network()
        if network is None:
            return _json_error("La red neuronal no está disponible.", 500)

        input_nodes = getattr(getattr(network, "input_layer", None), "weights", None)
        output_nodes = getattr(getattr(network, "output_layer", None), "weights", None)
        input_size = input_nodes.shape[1] if isinstance(input_nodes, np.ndarray) else None
        output_size = output_nodes.shape[0] if isinstance(output_nodes, np.ndarray) else None

        X_cf = _ensure_matrix_orientation(X_arr, target_rows=input_size)

        forward_helper = _get_forward_helper()
        layers = getattr(network, "layers", None)
        if layers is not None and hasattr(forward_helper, "forward_with_layers"):
            a_output, cache = forward_helper.forward_with_layers(X_cf, layers)
        else:
            hidden_layer = getattr(network, "hidden_layer", None)
            output_layer = getattr(network, "output_layer", None)
            if hidden_layer is None or output_layer is None:
                return _json_error("Capas ocultas/salida no disponibles.", 500)
            a_output, cache = forward_helper.full_forward_pass(
                X_cf,
                hidden_layer.weights,
                hidden_layer.biases,
                output_layer.weights,
                output_layer.biases,
            )

        z_hidden = cache.get("z_hidden") or cache.get("Z1")
        a_hidden = cache.get("a_hidden") or cache.get("A1")
        z_output = cache.get("z_output") or cache.get("Z2")
        softmax_out = cache.get("a_output") or cache.get("A2") or a_output

        # Registrar sesión de depuración para el endpoint de paso a paso.
        snapshot = _current_debug_snapshot()
        snapshot.update(
            {
                "X": X_cf,
                "Y": _ensure_matrix_orientation(_ensure_array(Y, "Y"), target_rows=output_size) if Y is not None else None,
                "forward": {
                    "X": X_cf,
                    "z_hidden": z_hidden,
                    "a_hidden": a_hidden,
                    "z_output": z_output,
                    "softmax": softmax_out,
                },
            }
        )

        if Y is not None:
            try:
                Y_cf = _ensure_matrix_orientation(_ensure_array(Y, "Y"), target_rows=output_size)
                _prepare_step_session(X_cf, Y_cf)
            except Exception:
                pass

        weights = network.get_weights() if hasattr(network, "get_weights") else {}
        bias_names = {
            "b_hidden": weights.get("b_hidden"),
            "b_output": weights.get("b_output"),
        }

        debug_logger = _get_debug_logger()
        if hasattr(debug_logger, "log_forward_pass"):
            try:
                debug_logger.log_forward_pass(
                    epoch=int(payload.get("epoch", 0)),
                    X=X_cf,
                    z_hidden=np.asarray(z_hidden),
                    a_hidden=np.asarray(a_hidden),
                    z_output=np.asarray(z_output),
                    a_output=np.asarray(softmax_out),
                )
            except Exception:
                pass

        response = {
            "inputs": {
                "X": _to_nested_list(X_cf),
                "shape": _shape_of(X_cf),
            },
            "z_hidden": _to_nested_list(z_hidden),
            "a_hidden": _to_nested_list(a_hidden),
            "z_output": _to_nested_list(z_output),
            "softmax": _to_nested_list(softmax_out),
            "weights": {k: _to_nested_list(v) for k, v in (weights or {}).items()},
            "biases": {k: _to_nested_list(v) for k, v in bias_names.items()},
            "dimensions": {
                "X": _shape_of(X_cf),
                "z_hidden": _shape_of(z_hidden),
                "a_hidden": _shape_of(a_hidden),
                "z_output": _shape_of(z_output),
                "softmax": _shape_of(softmax_out),
            },
        }
        return _json_ok(response)
    except Exception as exc:
        current_app.logger.exception("Error en /forward-debug")
        return _json_error(str(exc), 500)


@debug_api_bp.route("/backprop-debug", methods=["POST"])
def backprop_debug():
    """Expone el cálculo de deltas, gradientes y actualización de parámetros."""
    try:
        payload = request.get_json(force=True, silent=True) or {}
        network = _get_network()
        if network is None:
            return _json_error("La red neuronal no está disponible.", 500)

        X = payload.get("X")
        Y = payload.get("Y")

        snapshot = _current_debug_snapshot()
        if X is None:
            X = snapshot.get("X")
        if Y is None:
            Y = snapshot.get("Y")

        if X is None or Y is None:
            return _json_error("Se requieren 'X' y 'Y' para calcular backpropagation.", 400)

        X_arr = _ensure_matrix_orientation(_ensure_array(X, "X"), target_rows=getattr(getattr(network, "input_layer", None), "weights", np.empty((0, 0))).shape[1] if hasattr(getattr(network, "input_layer", None), "weights") and getattr(network.input_layer, "weights", None) is not None else None)
        Y_arr = _ensure_matrix_orientation(_ensure_array(Y, "Y"), target_rows=getattr(getattr(network, "output_layer", None), "weights", np.empty((0, 0))).shape[0] if hasattr(getattr(network, "output_layer", None), "weights") and getattr(network.output_layer, "weights", None) is not None else None)

        forward_helper = _get_forward_helper()
        layers = getattr(network, "layers", None)
        if layers is not None and hasattr(forward_helper, "forward_with_layers"):
            a_output, cache = forward_helper.forward_with_layers(X_arr, layers)
        else:
            hidden_layer = getattr(network, "hidden_layer", None)
            output_layer = getattr(network, "output_layer", None)
            if hidden_layer is None or output_layer is None:
                return _json_error("Capas ocultas/salida no disponibles.", 500)
            a_output, cache = forward_helper.full_forward_pass(
                X_arr,
                hidden_layer.weights,
                hidden_layer.biases,
                output_layer.weights,
                output_layer.biases,
            )

        # Backpropagation delegate
        backprop_helper = _get_backprop_helper()
        gradients = backprop_helper.run_backward_pass(cache, Y_arr, None, network.output_layer.weights)

        z_hidden = cache.get("z_hidden") or cache.get("Z1")
        a_hidden = cache.get("a_hidden") or cache.get("A1")
        z_output = cache.get("z_output") or cache.get("Z2")

        # Explicit educational calculations
        dZ2 = np.asarray(a_output) - Y_arr
        dA1 = np.dot(np.asarray(network.output_layer.weights).T, dZ2)
        sigmoid_hidden = Activations.sigmoid(np.asarray(z_hidden))
        sigmoid_prime = Activations.sigmoid_derivative(sigmoid_hidden)
        dZ1 = dA1 * sigmoid_prime

        dW2 = gradients.get("dW_hidden_output")
        db2 = gradients.get("db_output")
        dW1 = gradients.get("dW_input_hidden")
        db1 = gradients.get("db_hidden")

        lr = float(getattr(network, "learning_rate", current_app.config.get("LEARNING_RATE", 0.01)))
        W1 = np.asarray(network.hidden_layer.weights)
        b1 = np.asarray(network.hidden_layer.biases)
        W2 = np.asarray(network.output_layer.weights)
        b2 = np.asarray(network.output_layer.biases)

        updated = {
            "W_input_hidden": (W1 - lr * np.asarray(dW1)).tolist(),
            "b_hidden": (b1 - lr * np.asarray(db1)).tolist(),
            "W_hidden_output": (W2 - lr * np.asarray(dW2)).tolist(),
            "b_output": (b2 - lr * np.asarray(db2)).tolist(),
        }

        loss_value = cross_entropy_loss(Y_arr, np.asarray(a_output))

        debug_logger = _get_debug_logger()
        if hasattr(debug_logger, "log_backpropagation"):
            try:
                debug_logger.log_backpropagation(
                    epoch=int(payload.get("epoch", 0)),
                    X=X_arr,
                    A_hidden=np.asarray(a_hidden),
                    dZ1=np.asarray(dZ1),
                    dZ2=np.asarray(dZ2),
                    dW1=np.asarray(dW1),
                    db1=np.asarray(db1),
                    dW2=np.asarray(dW2),
                    db2=np.asarray(db2),
                )
            except Exception:
                pass

        snapshot.update(
            {
                "backprop": {
                    "dL_dA_output": None,
                    "dZ2": dZ2,
                    "dA1": dA1,
                    "sigmoid_hidden": sigmoid_hidden,
                    "sigmoid_prime": sigmoid_prime,
                    "dZ1": dZ1,
                    "dW2": dW2,
                    "db2": db2,
                    "dW1": dW1,
                    "db1": db1,
                    "updated": updated,
                    "loss": float(loss_value),
                }
            }
        )

        response = {
            "error_output": _to_nested_list(np.asarray(a_output) - Y_arr),
            "delta_output": _to_nested_list(dZ2),
            "delta_hidden": _to_nested_list(dZ1),
            "sigmoid_derivative": _to_nested_list(sigmoid_prime),
            "gradients": {
                "dW_input_hidden": _to_nested_list(dW1),
                "db_hidden": _to_nested_list(db1),
                "dW_hidden_output": _to_nested_list(dW2),
                "db_output": _to_nested_list(db2),
            },
            "weight_update": {
                "W_input_hidden": updated["W_input_hidden"],
                "W_hidden_output": updated["W_hidden_output"],
            },
            "bias_update": {
                "b_hidden": updated["b_hidden"],
                "b_output": updated["b_output"],
            },
            "dimensions": {
                "X": _shape_of(X_arr),
                "Y": _shape_of(Y_arr),
                "z_hidden": _shape_of(z_hidden),
                "a_hidden": _shape_of(a_hidden),
                "z_output": _shape_of(z_output),
                "delta_output": _shape_of(dZ2),
                "delta_hidden": _shape_of(dZ1),
            },
            "loss": float(loss_value),
        }
        return _json_ok(response)
    except Exception as exc:
        current_app.logger.exception("Error en /backprop-debug")
        return _json_error(str(exc), 500)


@debug_api_bp.route("/step-by-step", methods=["GET"])
def step_by_step():
    """Devuelve el siguiente paso matemático de la sesión educativa.

    El endpoint avanza paso a paso por forward, activaciones, softmax, loss,
    backward y gradients. Si hay un `StepByStepMode` disponible, lo utiliza;
    de lo contrario responde con la sesión almacenada por los endpoints debug.
    """
    try:
        mode = _get_step_mode()
        action = (request.args.get("action") or "next").lower()

        if mode is not None:
            if action == "reset" and hasattr(mode, "reset"):
                step = mode.reset()
            elif action == "previous" and hasattr(mode, "previous_step"):
                step = mode.previous_step()
            elif action == "current" and hasattr(mode, "current_step"):
                step = mode.current_step()
            else:
                step = mode.next_step() if hasattr(mode, "next_step") else mode.current_step()

            if step is not None:
                return _json_ok(
                    {
                        "source": "StepByStepMode",
                        "step": {
                            "name": getattr(step, "name", None),
                            "operation": getattr(step, "operation", None),
                            "formula": getattr(step, "formula", None),
                            "note": getattr(step, "note", None),
                            "matrices": {k: _to_nested_list(v) for k, v in getattr(step, "matrices", {}).items()},
                            "result": getattr(step, "result", None),
                        },
                    }
                )

        snapshot = _current_debug_snapshot()
        steps = snapshot.get("step_sequence")
        index = int(snapshot.get("step_index", 0))

        if not steps:
            # Build a small educational sequence from the latest forward/backprop info.
            fwd = snapshot.get("forward", {})
            bwd = snapshot.get("backprop", {})
            if not fwd:
                return _json_error("No hay sesión matemática activa. Ejecute /forward-debug primero.", 404)

            steps = [
                {
                    "name": "forward",
                    "operation": "Cargar entradas",
                    "formula": "X ∈ ℝ^(n×m)",
                    "matrices": {"X": fwd.get("X")},
                    "result": {"shape": _shape_of(fwd.get("X"))},
                },
                {
                    "name": "activations",
                    "operation": "Capa oculta",
                    "formula": "A1 = sigmoid(Z1)",
                    "matrices": {"Z1": fwd.get("z_hidden"), "A1": fwd.get("a_hidden")},
                    "result": {"shape": _shape_of(fwd.get("a_hidden"))},
                },
                {
                    "name": "softmax",
                    "operation": "Capa salida",
                    "formula": "A2 = softmax(Z2)",
                    "matrices": {"Z2": fwd.get("z_output"), "A2": fwd.get("softmax")},
                    "result": {"shape": _shape_of(fwd.get("softmax"))},
                },
            ]

            if bwd:
                steps.extend(
                    [
                        {
                            "name": "loss",
                            "operation": "Cross-entropy",
                            "formula": "L = -mean(sum(Y * log(A2)))",
                            "matrices": {"Y": snapshot.get("Y"), "A2": fwd.get("softmax")},
                            "result": {"loss": bwd.get("loss")},
                        },
                        {
                            "name": "backward",
                            "operation": "Delta de salida",
                            "formula": "dZ2 = A2 - Y",
                            "matrices": {"dZ2": bwd.get("dZ2")},
                            "result": {"shape": _shape_of(bwd.get("dZ2"))},
                        },
                        {
                            "name": "gradients",
                            "operation": "Gradientes y actualización",
                            "formula": "dW = (1/m) dZ @ A_prev.T",
                            "matrices": {"dW1": bwd.get("dW1"), "db1": bwd.get("db1"), "dW2": bwd.get("dW2"), "db2": bwd.get("db2")},
                            "result": {"updated": True},
                        },
                    ]
                )

            snapshot["step_sequence"] = steps
            snapshot["step_index"] = 0
            index = 0

        if action == "reset":
            index = 0
        elif action == "previous":
            index = max(0, index - 1)
        elif action in {"next", "advance"}:
            index = min(index + 1, len(steps) - 1)

        snapshot["step_index"] = index
        step = steps[index]

        # Normalize possible StepRecord or dict.
        if hasattr(step, "matrices"):
            step_payload = {
                "name": getattr(step, "name", None),
                "operation": getattr(step, "operation", None),
                "formula": getattr(step, "formula", None),
                "note": getattr(step, "note", None),
                "matrices": {k: _to_nested_list(v) for k, v in getattr(step, "matrices", {}).items()},
                "result": getattr(step, "result", None),
            }
        else:
            step_payload = {
                "name": step.get("name"),
                "operation": step.get("operation"),
                "formula": step.get("formula"),
                "note": step.get("note"),
                "matrices": {k: _to_nested_list(v) for k, v in step.get("matrices", {}).items()},
                "result": step.get("result"),
            }

        return _json_ok({"source": "session", "step_index": index, "total_steps": len(steps), "step": step_payload})
    except Exception as exc:
        current_app.logger.exception("Error en /step-by-step")
        return _json_error(str(exc), 500)


@debug_api_bp.route("/debug-logs", methods=["GET"])
def debug_logs():
    """Devuelve logs completos, matrices y derivadas para inspección educativa."""
    try:
        debug_logger = _get_debug_logger()
        network = _get_network()

        snapshot = _current_debug_snapshot()
        forward_cache = snapshot.get("forward", {})
        backprop_cache = snapshot.get("backprop", {})

        weights = network.get_weights() if network is not None and hasattr(network, "get_weights") else {}

        logs = getattr(debug_logger, "get_logs", lambda: getattr(debug_logger, "logs", []))()
        payload = {
            "logs": logs,
            "matrices": {
                "weights": {k: _to_nested_list(v) for k, v in (weights or {}).items()},
                "forward": {k: _to_nested_list(v) for k, v in forward_cache.items()},
                "backprop": {k: _to_nested_list(v) for k, v in backprop_cache.items()},
            },
            "derivatives": {
                "sigmoid": _to_nested_list(backprop_cache.get("sigmoid_prime")),
                "delta_output": _to_nested_list(backprop_cache.get("dZ2")),
                "delta_hidden": _to_nested_list(backprop_cache.get("dZ1")),
            },
            "history": {
                "step_sequence_length": len(snapshot.get("step_sequence", [])) if isinstance(snapshot.get("step_sequence", []), list) else 0,
                "current_step_index": snapshot.get("step_index", 0),
            },
            "summary": {
                "weights": {k: _matrix_summary(v) for k, v in (weights or {}).items() if v is not None},
                "forward": {k: _matrix_summary(v) for k, v in forward_cache.items() if isinstance(v, np.ndarray) and v.size},
                "backprop": {k: _matrix_summary(v) for k, v in backprop_cache.items() if isinstance(v, np.ndarray) and v.size},
            },
        }
        return _json_ok(payload)
    except Exception as exc:
        current_app.logger.exception("Error en /debug-logs")
        return _json_error(str(exc), 500)
