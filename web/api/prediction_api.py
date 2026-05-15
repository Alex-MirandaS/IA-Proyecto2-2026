"""API REST para predicciones desde imágenes (cámara / uploads).

Endpoints:
- POST /predict         : recibe imagen base64 o multipart file y devuelve predicción JSON
- POST /predict-debug   : ejecuta forward paso a paso y devuelve Z/A intermedios
- GET  /network-state   : devuelve pesos actuales y estado de activaciones

Diseñado para integrarse con las instancias compartidas creadas en `app.py`.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, Optional

import numpy as np
from flask import Blueprint, current_app, jsonify, request

try:
    from PIL import Image
except Exception:
    Image = None  # type: ignore

try:
    from image_processing.preprocessing import preprocess_image
    from image_processing.grayscale import convert_to_grayscale
    from image_processing.resize import resize_to_mnist_format
    from image_processing.flatten import flatten_image, reshape_to_column_vector
except Exception:
    from preprocessing import preprocess_image  # type: ignore
    from grayscale import convert_to_grayscale  # type: ignore
    from resize import resize_to_mnist_format  # type: ignore
    from flatten import flatten_image, reshape_to_column_vector  # type: ignore

try:
    from neural_network.activations import Activations
except Exception:
    from activations import Activations  # type: ignore

try:
    from visualization.network_visualizer import NetworkVisualizer
except Exception:
    NetworkVisualizer = None  # type: ignore


prediction_api_bp = Blueprint("prediction_api", __name__)


def _json_ok(data: Dict[str, Any]) -> Any:
    return jsonify({"success": True, "data": data})


def _json_error(message: str, code: int = 400) -> Any:
    return jsonify({"success": False, "error": message}), code


def _get_network():
    return current_app.extensions.get("neural_network")


def _decode_base64_image(data: str):
    """Decode base64 image (supports data URLs). Returns a PIL.Image or raises."""
    if Image is None:
        raise RuntimeError("Pillow (PIL) is required for image decoding")

    if data.startswith("data:"):
        # strip data:image/png;base64, prefix
        try:
            header, b64 = data.split(",", 1)
        except ValueError:
            raise ValueError("Invalid data URL format")
        data = b64

    try:
        raw = base64.b64decode(data)
    except Exception as exc:
        raise ValueError(f"Invalid base64 data: {exc}")

    return Image.open(io.BytesIO(raw)).convert("RGB")


@prediction_api_bp.route("/predict", methods=["POST"])
def predict():
    """Recibe imagen (base64 en JSON o multipart file) y devuelve predicción.

    JSON body example: {"image": "data:image/png;base64,..."}
    Or multipart form: file field named `file`.
    """
    try:
        # Accept multipart file
        if "file" in request.files:
            f = request.files["file"]
            img = Image.open(f.stream).convert("RGB") if Image is not None else None
        else:
            data = None
            if request.is_json:
                payload = request.get_json(force=True)
                data = payload.get("image")
            else:
                data = request.form.get("image") or request.values.get("image")

            if not data:
                return _json_error("No image provided."), 400

            img = _decode_base64_image(data)

        # Preprocess image to 784 vector using pipeline
        arr = np.asarray(img)
        vector = preprocess_image(arr)
        # Ensure column shape (784, 1)
        X = reshape_to_column_vector(np.asarray(vector, dtype=float))

        network = _get_network()
        if network is None:
            return _json_error("Neural network not available.", 500)

        # Predict probabilities and class
        probs = network.predict_proba(X)
        preds = network.predict(X)

        # For single-sample input, extract first column
        if probs.ndim == 2 and probs.shape[1] >= 1:
            probs_list = probs[:, 0].tolist()
        else:
            probs_list = probs.tolist()

        predicted = int(preds[0]) if hasattr(preds, "__len__") else int(preds)
        confidence = float(max(probs_list)) if probs_list else 0.0

        # Attempt to return hidden activations if available in last forward cache
        a_hidden = None
        try:
            _, cache = network.forward_pass(X)
            a_hidden = cache.get("a_hidden") if isinstance(cache, dict) else None
            a_output = cache.get("a_output") if isinstance(cache, dict) else None
        except Exception:
            a_hidden = None
            a_output = None

        def _to_nested_list(arr):
            if arr is None:
                return None
            a = np.asarray(arr)
            # If matrix with batch dimension, return first column
            if a.ndim == 2 and a.shape[1] >= 1:
                return a[:, 0].tolist()
            return a.flatten().tolist()

        payload = {
            "predicted": predicted,
            "probabilities": probs_list,
            "confidence": confidence,
            "a_hidden": _to_nested_list(a_hidden),
            "a_output": _to_nested_list(a_output),
        }
        return _json_ok(payload)
    except Exception as exc:
        current_app.logger.exception("Error en /predict")
        return _json_error(str(exc), 500)


@prediction_api_bp.route("/predict-debug", methods=["POST"])
def predict_debug():
    """Ejecuta forward paso a paso y devuelve Z/A y pesos utilizados."""
    try:
        # Input handling (same as /predict)
        if "file" in request.files:
            f = request.files["file"]
            img = Image.open(f.stream).convert("RGB") if Image is not None else None
        else:
            payload = request.get_json(force=True) if request.is_json else {}
            data = payload.get("image")
            if not data:
                return _json_error("No image provided."), 400
            img = _decode_base64_image(data)

        arr = np.asarray(img)
        vector = preprocess_image(arr)
        X = reshape_to_column_vector(np.asarray(vector, dtype=float))

        network = _get_network()
        if network is None:
            return _json_error("Neural network not available.", 500)

        # Use the network's forward module to get cache
        try:
            A_output, cache = network.forward.forward_with_layers(X, network.layers)
        except Exception:
            # Fallback to forward.forward_pass compatibility
            A_output, cache = network.forward.forward_pass(X, network.hidden_layer.weights, network.hidden_layer.biases, network.output_layer.weights, network.output_layer.biases)  # type: ignore

        # Extract Z/A
        z_hidden = cache.get("z_hidden") or cache.get("Z1")
        a_hidden = cache.get("a_hidden") or cache.get("A1")
        z_output = cache.get("z_output") or cache.get("Z2")
        a_output = cache.get("a_output") or cache.get("A2") or A_output

        weights = network.get_weights() if hasattr(network, "get_weights") else {}

        def _safe_to_list(x):
            if x is None:
                return None
            return np.asarray(x).tolist()

        payload = {
            "z_hidden": _safe_to_list(z_hidden),
            "a_hidden": _safe_to_list(a_hidden),
            "z_output": _safe_to_list(z_output),
            "a_output": _safe_to_list(a_output),
            "weights": {k: _safe_to_list(v) for k, v in (weights or {}).items()},
        }

        return _json_ok(payload)
    except Exception as exc:
        current_app.logger.exception("Error en /predict-debug")
        return _json_error(str(exc), 500)


@prediction_api_bp.route("/network-state", methods=["GET"])
def network_state():
    """Devuelve pesos actuales, y si es posible información de activaciones y visual.

    Preparado para integrarse con `NetworkVisualizer` si está disponible.
    """
    try:
        network = _get_network()
        if network is None:
            return _json_error("Neural network not available.", 500)

        weights = network.get_weights() if hasattr(network, "get_weights") else {}

        # Try to obtain last activations via a dummy forward if none cached
        activations = None
        try:
            # If the network saved recent cache, use it; otherwise skip expensive forward.
            if hasattr(network, "forward") and getattr(network.forward, "cache", None):
                cache = network.forward.cache
                activations = {
                    "a_hidden": cache.get("a_hidden") and np.asarray(cache.get("a_hidden")).tolist(),
                    "a_output": cache.get("a_output") and np.asarray(cache.get("a_output")).tolist(),
                }
        except Exception:
            activations = None

        visual_info = None
        try:
            if NetworkVisualizer is not None:
                vis = NetworkVisualizer(network, interactive=False)
                # The visualizer is heavy; return only a lightweight summary.
                visual_info = {
                    "layers": {"input": vis.layer_nodes.get("input"), "hidden": vis.layer_nodes.get("hidden"), "output": vis.layer_nodes.get("output")}
                }
        except Exception:
            visual_info = None

        payload = {"weights": {k: (np.asarray(v).tolist() if v is not None else None) for k, v in (weights or {}).items()}, "activations": activations, "visual": visual_info}
        return _json_ok(payload)
    except Exception as exc:
        current_app.logger.exception("Error en /network-state")
        return _json_error(str(exc), 500)

