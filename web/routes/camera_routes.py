"""
Rutas de cámara para la interfaz web.

Este módulo recibe imágenes capturadas desde el frontend, valida su formato y
las guarda temporalmente dentro de web/static/uploads/ para que otras capas de
la aplicación puedan reutilizarlas.

Importante:
- Aquí no se hace predicción.
- La lógica de captura de webcam vive en image_processing/camera_handler.py.
- El almacenamiento temporal usa utilidades comunes de utils/file_utils.py.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from flask import Blueprint, current_app, jsonify, request
from werkzeug.utils import secure_filename

try:
	from PIL import Image
except Exception:
	Image = None  # type: ignore

try:
	from image_processing.camera_handler import CameraHandler
except Exception:
	from camera_handler import CameraHandler  # type: ignore

try:
	from utils.file_utils import ensure_directory_exists, generate_timestamp
except Exception:
	from file_utils import ensure_directory_exists, generate_timestamp  # type: ignore


camera_routes_bp = Blueprint("camera_routes", __name__)


def _json_ok(data: Dict[str, Any]) -> Any:
	return jsonify({"success": True, "data": data})


def _json_error(message: str, code: int = 400) -> Any:
	return jsonify({"success": False, "error": message}), code


def _uploads_dir() -> Path:
	"""Ubicación temporal de imágenes: web/static/uploads/."""
	return Path(__file__).resolve().parents[1] / "static" / "uploads"


def _ensure_uploads_dir() -> Path:
	"""Crea el directorio temporal si todavía no existe."""
	uploads = _uploads_dir()
	ensure_directory_exists(str(uploads))
	return uploads


def _max_upload_bytes() -> int:
	"""Tamaño máximo permitido para una imagen, por defecto 5 MB."""
	return int(current_app.config.get("MAX_CAMERA_IMAGE_BYTES", 5 * 1024 * 1024))


def _decode_base64_image(data: str) -> bytes:
	"""Convierte una imagen base64 o data URL en bytes crudos."""
	if data.startswith("data:"):
		try:
			_, data = data.split(",", 1)
		except ValueError:
			raise ValueError("Formato data URL inválido")
	try:
		return base64.b64decode(data)
	except Exception as exc:
		raise ValueError(f"Base64 inválido: {exc}")


def _image_from_bytes(raw: bytes):
	"""Valida los bytes y devuelve una imagen PIL en RGB."""
	if Image is None:
		raise RuntimeError("Pillow no está disponible")
	try:
		img = Image.open(io.BytesIO(raw))
		return img.convert("RGB")
	except Exception as exc:
		raise ValueError(f"No se pudo abrir la imagen: {exc}")


def _save_image(image, prefix: str = "camera") -> Tuple[str, str]:
	"""
	Guarda una imagen temporal en web/static/uploads/.

	Returns:
		tuple: (ruta_relativa_web, ruta_absoluta)
	"""
	uploads_dir = _ensure_uploads_dir()
	timestamp = generate_timestamp()
	filename = secure_filename(f"{prefix}_{timestamp}.png")
	abs_path = uploads_dir / filename

	image.save(abs_path, format="PNG")

	# Ruta pública para que el frontend pueda mostrar la imagen.
	rel_path = f"/static/uploads/{filename}"
	return rel_path, str(abs_path)


def _extract_image_from_request() -> Tuple[Any, str]:
	"""
	Extrae una imagen desde el request.

	Acepta:
	- multipart/form-data con campo `file`
	- JSON con campo `image` (base64/data URL)
	- form data con campo `image`
	"""
	if "file" in request.files:
		file = request.files["file"]
		if not file or file.filename == "":
			raise ValueError("Archivo vacío")

		raw = file.read()
		if not raw:
			raise ValueError("No se recibieron datos de imagen")
		if len(raw) > _max_upload_bytes():
			raise ValueError("La imagen supera el tamaño permitido")

		img = _image_from_bytes(raw)
		return img, file.filename

	image_data = None
	if request.is_json:
		payload = request.get_json(force=True) or {}
		image_data = payload.get("image") or payload.get("frame")
	else:
		image_data = request.form.get("image") or request.form.get("frame")

	if not image_data:
		raise ValueError("No se proporcionó imagen")

	raw = _decode_base64_image(image_data)
	if len(raw) > _max_upload_bytes():
		raise ValueError("La imagen supera el tamaño permitido")

	img = _image_from_bytes(raw)
	return img, "captured_image"


def _camera_available() -> bool:
	"""
	Verifica si la cámara está disponible.

	Se usa CameraHandler para mantener la integración con el módulo de cámara,
	pero la captura real del frontend sigue siendo responsabilidad del cliente web.
	"""
	handler = CameraHandler()
	try:
		handler.start_camera()
		return True
	except Exception:
		return False
	finally:
		try:
			handler.stop_camera()
		except Exception:
			pass


@camera_routes_bp.route("", methods=["GET"])
def camera_status():
	"""
	GET 

	Devuelve el estado de disponibilidad de la cámara.

	Esta ruta no captura imágenes; solo informa al frontend si la cámara puede
	abrirse. El frontend puede usar esta información para activar/desactivar
	botones de captura.
	"""
	try:
		available = _camera_available()
		return _json_ok(
			{
				"available": available,
				"status": "ready" if available else "unavailable",
				"timestamp": generate_timestamp(),
			}
		)
	except Exception as exc:
		current_app.logger.exception("Error consultando cámara")
		return _json_error(f"Error verificando cámara: {exc}", 500)


@camera_routes_bp.route("/capture", methods=["POST"])
def capture_image():
	"""
	POST /capture

	Recibe una imagen capturada desde el frontend y la guarda temporalmente.

	Flujo:
	1. El frontend captura el canvas/video y envía la imagen.
	2. Aquí se valida el formato y tamaño.
	3. La imagen se guarda en web/static/uploads/.
	4. Se devuelve la ruta pública para poder previsualizarla.

	No se realiza predicción en este punto.
	"""
	try:
		image, source_name = _extract_image_from_request()
		rel_path, abs_path = _save_image(image, prefix="capture")

		return _json_ok(
			{
				"status": "saved",
				"image_path": rel_path,
				"absolute_path": abs_path,
				"source": source_name,
				"timestamp": generate_timestamp(),
			}
		)
	except ValueError as exc:
		return _json_error(str(exc), 400)
	except Exception as exc:
		current_app.logger.exception("Error recibiendo captura")
		return _json_error(f"Error al recibir captura: {exc}", 500)


@camera_routes_bp.route("/upload", methods=["POST"])
def upload_image():
	"""
	POST /upload

	Permite subir una imagen manualmente desde el frontend.

	Este endpoint reutiliza el mismo almacenamiento temporal que la captura,
	pero está pensado para archivos cargados por el usuario desde disco.
	"""
	try:
		image, source_name = _extract_image_from_request()
		rel_path, abs_path = _save_image(image, prefix="upload")

		return _json_ok(
			{
				"status": "saved",
				"image_path": rel_path,
				"absolute_path": abs_path,
				"source": source_name,
				"timestamp": generate_timestamp(),
			}
		)
	except ValueError as exc:
		return _json_error(str(exc), 400)
	except Exception as exc:
		current_app.logger.exception("Error subiendo imagen")
		return _json_error(f"Error al subir imagen: {exc}", 500)

