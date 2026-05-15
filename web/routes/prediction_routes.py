"""
Rutas de predicción para la interfaz educativa de la red neuronal.

Este módulo proporciona las rutas HTTP para:
- Renderizar la vista de predicción (prediction.html)
- Recibir imágenes del usuario (cámara o upload)
- Procesar imágenes a través del pipeline de preprocesamiento
- Ejecutar predicciones con la red neuronal entrenada
- Devolver resultados (dígito, probabilidades, métricas)

Las rutas actúan como puente entre la interfaz web y:
- `image_processing/`: pipeline grayscale -> resize -> normalize -> flatten
- `neural_network/network.py`: orquestador de la red
- `web/api/prediction_api.py`: endpoints JSON de predicción (alternativo)

Nota importante: TODA la lógica matemática ocurre en módulos especializados:
- image_processing/: preprocesamiento de imágenes
- neural_network/: forward propagation para predicciones
- visualization/: visualización de resultados

Estas rutas solo coordinan templates, recepción de entrada y formateo de salida.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, Optional

import numpy as np
from flask import Blueprint, render_template, jsonify, request, current_app

try:
    from PIL import Image
except Exception:
    Image = None  # type: ignore

try:
    from image_processing.preprocessing import preprocess_image
    from image_processing.flatten import reshape_to_column_vector
except ImportError:
    from preprocessing import preprocess_image  # type: ignore
    from flatten import reshape_to_column_vector  # type: ignore

try:
    from neural_network.network import NeuralNetwork
except ImportError:
    from network import NeuralNetwork  # type: ignore


# ============================================================================
# Blueprint Registration
# ============================================================================

prediction_routes_bp = Blueprint(
    "prediction_routes",
    __name__,
    template_folder="../templates",
    static_folder="../static",
)


# ============================================================================
# Helper Functions
# ============================================================================

def _json_ok(data: Dict[str, Any]) -> Any:
    """Devuelve respuesta JSON exitosa con datos envueltos."""
    return jsonify({"success": True, "data": data})


def _json_error(message: str, code: int = 400) -> Any:
    """Devuelve respuesta JSON de error con mensaje."""
    return jsonify({"success": False, "error": message}), code


def _get_network() -> Optional[NeuralNetwork]:
    """
    Recupera la instancia de la red neuronal desde `current_app.extensions`.
    
    Flask mantiene referencias a componentes compartidos en app.extensions
    para que todas las rutas puedan acceder a la misma red neuronal entrenada.
    """
    return current_app.extensions.get("neural_network")


def _decode_base64_image(data: str):
    """
    Decodifica una imagen en base64 (soporta data URLs tipo "data:image/png;base64,...").
    
    Args:
        data: string en base64, posiblemente con prefijo data URL
        
    Returns:
        PIL.Image: imagen en RGB
        
    Raises:
        ValueError: si el formato es inválido
        RuntimeError: si Pillow no está disponible
    """
    if Image is None:
        raise RuntimeError("Pillow (PIL) es requerido para decodificar imágenes")

    # Remover prefijo data URL si existe: "data:image/png;base64,"
    if data.startswith("data:"):
        try:
            header, b64 = data.split(",", 1)
        except ValueError:
            raise ValueError("Formato data URL inválido")
        data = b64

    # Decodificar base64 a bytes
    try:
        raw = base64.b64decode(data)
    except Exception as exc:
        raise ValueError(f"Datos base64 inválidos: {exc}")

    # Abrir como imagen PIL y convertir a RGB
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return img
    except Exception as exc:
        raise ValueError(f"No se puede abrir imagen: {exc}")


def _preprocess_image_array(image_array: np.ndarray) -> np.ndarray:
    """
    Ejecuta el pipeline completo de preprocesamiento en una imagen.
    
    Pipeline (orden requerido):
    1) Escala de grises (RGB -> 1 canal)
    2) Redimensionar a 28x28 (tamaño esperado por MNIST)
    3) Normalizar a [0, 1] (mejora estabilidad del entrenamiento)
    4) Aplanar a vector 784 (requerido por capas fully connected)
    
    Args:
        image_array: NumPy array de imagen (RGB o cualquier formato)
        
    Returns:
        np.ndarray: vector aplanado de 784 elementos, normalizado
        
    Raises:
        ValueError: si algún paso del pipeline falla
        TypeError: si la entrada no es un ndarray
    """
    try:
        # Ejecutar pipeline completo (implementado en image_processing/preprocessing.py)
        vector = preprocess_image(image_array)
        
        # Asegurar formato correcto: vector 784 como (784, 1) para forward pass
        X = reshape_to_column_vector(np.asarray(vector, dtype=np.float32))
        
        return X
    except Exception as exc:
        current_app.logger.exception(f"Error en preprocesamiento de imagen: {exc}")
        raise ValueError(f"Error preprocesando imagen: {exc}")


# ============================================================================
# Routes
# ============================================================================

@prediction_routes_bp.route("", methods=["GET"])
def prediction_page():
    """
    GET /prediction
    
    Renderiza la página principal de predicción (prediction.html).
    
    Esta ruta devuelve el template HTML que contiene:
    - Interfaz de cámara o upload de imagen
    - Controles para procesar la imagen
    - Área para mostrar imagen capturada/subida
    - Panel de resultados (dígito predicho, probabilidades)
    - Indicador de confianza
    - Visualización de capas internas (si se habilita debug)
    
    El frontend hace llamadas AJAX a /prediction/upload y /prediction/predict
    para enviar imágenes y recibir predicciones.
    
    Returns:
        HTML: Renderizado de prediction.html
    """
    try:
        return render_template("prediction.html")
    except Exception as exc:
        current_app.logger.exception("Error renderizando prediction.html")
        return _json_error(f"Error al cargar página de predicción: {exc}", 500)


@prediction_routes_bp.route("/upload", methods=["POST"])
def upload_image():
    """
    POST /prediction/upload
    
    Recibe una imagen del frontend (cámara o upload) y la almacena temporalmente.
    
    Este endpoint actúa como "receptor" de la imagen:
    1. Acepta la imagen en uno de estos formatos:
       - multipart/form-data: campo `file` con archivo binario
       - JSON: {"image": "data:image/png;base64,..."} 
    2. Decodifica/procesa la imagen para validar que es válida
    3. Almacena en sesión/memoria para que /prediction/predict la use
    4. Devuelve JSON confirmando recepción
    
    Un endpoint separado permite validar la imagen ANTES de ejecutar
    forward propagation (que es computacionalmente más costoso).
    
    Formats aceptados:
    - Multipart file upload: form field 'file'
    - Base64 data URL: JSON {"image": "data:image/png;base64,..."}
    - Raw base64: JSON {"image": "iVBORw0KGgo..."} 
    - Form field: image=data:image/png;base64,...
    
    Returns:
        JSON: {
            "success": True,
            "data": {
                "received": True,
                "image_shape": [altura, ancho],
                "image_channels": 3,
                "timestamp": float
            }
        }
        Or: {"success": False, "error": "..."}
    """
    try:
        image_array = None
        
        # Opción 1: archivo multipart
        if "file" in request.files:
            file = request.files["file"]
            if file.filename == "":
                return _json_error("Archivo vacío", 400)
            
            try:
                img = Image.open(file.stream).convert("RGB") if Image is not None else None
                if img is None:
                    return _json_error("Pillow no disponible para procesar imágenes", 500)
                image_array = np.asarray(img)
            except Exception as exc:
                return _json_error(f"No se puede procesar archivo: {exc}", 400)
        
        # Opción 2: base64 en JSON
        elif request.is_json:
            payload = request.get_json(force=True)
            image_data = payload.get("image")
            
            if not image_data:
                return _json_error("Campo 'image' requerido en JSON", 400)
            
            try:
                img = _decode_base64_image(image_data)
                image_array = np.asarray(img)
            except Exception as exc:
                return _json_error(f"Error decodificando imagen base64: {exc}", 400)
        
        # Opción 3: formdata con base64
        elif request.form.get("image"):
            try:
                img = _decode_base64_image(request.form.get("image"))
                image_array = np.asarray(img)
            except Exception as exc:
                return _json_error(f"Error decodificando imagen base64: {exc}", 400)
        
        else:
            return _json_error("No se proporcionó imagen (multipart file o JSON requerido)", 400)
        
        # Validar imagen
        if image_array is None:
            return _json_error("No se pudo procesar la imagen", 400)
        
        if image_array.ndim not in (2, 3):
            return _json_error(f"Formato de imagen inválido: {image_array.ndim}D", 400)
        
        # Almacenar en sesión para que /prediction/predict la use
        current_app.extensions["last_uploaded_image"] = image_array
        
        import time
        payload = {
            "received": True,
            "image_shape": list(image_array.shape[:2]),  # [altura, ancho]
            "image_channels": image_array.shape[2] if image_array.ndim == 3 else 1,
            "timestamp": time.time(),
        }
        
        return _json_ok(payload)
    
    except Exception as exc:
        current_app.logger.exception("Error en /prediction/upload")
        return _json_error(f"Error al recibir imagen: {exc}", 500)


@prediction_routes_bp.route("/predict", methods=["POST"])
def predict():
    """
    POST /prediction/predict
    
    Procesa la imagen almacenada y ejecuta predicción con la red neuronal.
    
    Este endpoint realiza la predicción completa:
    
    1. **Preprocesamiento**:
       - Recupera imagen subida previamente (/prediction/upload)
       - Ejecuta pipeline: grayscale -> resize(28x28) -> normalize -> flatten
       - Devuelve vector 784 normalizado a [0, 1]
       
    2. **Forward Propagation**:
       - Pasa vector a través de red neuronal entrenada
       - Input layer: 784 -> Hidden layer: 64 -> Output layer: 10
       - Obtiene probabilidades softmax para cada dígito (0-9)
       
    3. **Extracción de resultados**:
       - Dígito predicho: argmax de probabilidades
       - Confianza: probabilidad máxima
       - Todas las probabilidades: array 10 elementos
       
    4. **Retorno educativo**:
       - Vector procesado: para visualización en frontend
       - Activaciones intermedias (si disponibles): para debugging
       - Métricas de confianza
    
    Parameters (JSON, opcional):
        - include_hidden: bool | incluir activaciones hidden layer [default: False]
    
    Returns:
        JSON: {
            "success": True,
            "data": {
                "predicted_digit": 7,
                "confidence": 0.95,
                "probabilities": [0.001, 0.002, ..., 0.95],
                "processed_vector": [0.0, 0.1, 0.5, ...],  # 784 elementos
                "a_hidden": [...]  # si include_hidden=True
            }
        }
        Or: {"success": False, "error": "..."}
    """
    try:
        # Recuperar imagen del upload anterior
        image_array = current_app.extensions.get("last_uploaded_image")
        if image_array is None:
            return _json_error(
                "No hay imagen cargada. Primero envíe imagen con POST /prediction/upload",
                400,
            )
        
        # Obtener red neuronal
        network = _get_network()
        if network is None:
            return _json_error("Red neuronal no inicializada", 500)
        
        # Parámetros opcionales del request
        payload = request.get_json(force=True) if request.is_json else {}
        include_hidden = bool(payload.get("include_hidden", False))
        
        # Preprocesar imagen: grayscale -> resize -> normalize -> flatten
        current_app.logger.debug("Iniciando preprocesamiento de imagen")
        X = _preprocess_image_array(image_array)
        current_app.logger.debug(f"Vector preprocesado: shape={X.shape}")
        
        # Ejecutar forward propagation en red entrenada
        current_app.logger.debug("Ejecutando forward propagation")
        probs, cache = network.forward_pass(X)
        
        # Extraer predicción y confianza
        # probs tiene forma (10,) or (10, 1) con probabilidades softmax
        probs_array = np.asarray(probs)
        if probs_array.ndim == 2:
            probs_array = probs_array[:, 0]
        
        predicted_digit = int(np.argmax(probs_array))
        confidence = float(probs_array[predicted_digit])
        probabilities = probs_array.tolist()
        
        # Preparar respuesta
        response_data = {
            "predicted_digit": predicted_digit,
            "confidence": confidence,
            "probabilities": probabilities,
            "processed_vector": X.flatten().tolist(),  # 784 elementos
        }
        
        # Agregar activaciones hidden si se solicita (para visualización educativa)
        if include_hidden:
            a_hidden = cache.get("a_hidden") if isinstance(cache, dict) else None
            if a_hidden is not None:
                a_hidden_array = np.asarray(a_hidden)
                if a_hidden_array.ndim == 2:
                    a_hidden_array = a_hidden_array[:, 0]
                response_data["a_hidden"] = a_hidden_array.tolist()
        
        current_app.logger.info(
            f"Predicción completada: dígito={predicted_digit}, confianza={confidence:.4f}"
        )
        
        return _json_ok(response_data)
    
    except ValueError as exc:
        current_app.logger.warning(f"Error de validación en /prediction/predict: {exc}")
        return _json_error(str(exc), 400)
    except Exception as exc:
        current_app.logger.exception("Error en /prediction/predict")
        return _json_error(f"Error en predicción: {exc}", 500)


@prediction_routes_bp.route("/status", methods=["GET"])
def prediction_status():
    """
    GET /prediction/status
    
    Devuelve información de estado del módulo de predicción.
    
    Útil para validar que la red está lista antes de enviar imágenes.
    
    Returns:
        JSON: {
            "success": True,
            "data": {
                "network_ready": True,
                "image_uploaded": True,
                "input_size": 784,
                "hidden_size": 64,
                "output_size": 10
            }
        }
    """
    try:
        network = _get_network()
        image_uploaded = current_app.extensions.get("last_uploaded_image") is not None
        
        input_size = getattr(network, "input_layer", None)
        input_size = getattr(input_size, "size", 784) if input_size else 784
        
        hidden_size = getattr(network, "hidden_layer", None)
        hidden_size = getattr(hidden_size, "size", 64) if hidden_size else 64
        
        output_size = getattr(network, "output_layer", None)
        output_size = getattr(output_size, "size", 10) if output_size else 10
        
        return _json_ok({
            "network_ready": network is not None,
            "image_uploaded": image_uploaded,
            "input_size": input_size,
            "hidden_size": hidden_size,
            "output_size": output_size,
        })
    except Exception as exc:
        current_app.logger.exception("Error en /status")
        return _json_error(f"Error obteniendo estado: {exc}", 500)


@prediction_routes_bp.route("/clear", methods=["POST"])
def clear_image():
    """
    POST /prediction/clear
    
    Limpia la imagen almacenada en sesión.
    
    Útil para permitir que el usuario descarte la imagen actual y cargue una nueva.
    
    Returns:
        JSON: {"success": True, "data": {"cleared": True}}
    """
    try:
        if "last_uploaded_image" in current_app.extensions:
            del current_app.extensions["last_uploaded_image"]
        
        return _json_ok({"cleared": True})
    except Exception as exc:
        current_app.logger.exception("Error en /prediction/clear")
        return _json_error(f"Error limpiando imagen: {exc}", 500)

