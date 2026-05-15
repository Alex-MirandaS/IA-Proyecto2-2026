"""Aplicación principal Flask para el laboratorio educativo de red neuronal.

Este archivo actúa como orquestador del sistema:
- crea la app Flask
- carga la configuración global
- inicializa Flask-SocketIO
- registra blueprints web y API
- expone instancias compartidas para entrenamiento, predicción y debug
- centraliza manejo de uploads y errores

No contiene lógica matemática de la red neuronal.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

from config import Config
from image_processing.camera_handler import CameraHandler
from neural_network.debug_logger import DebugLogger
from neural_network.network import NeuralNetwork
from training.trainer import Trainer
from web.api import debug_api_bp, prediction_api_bp, training_api_bp
from web.routes.camera_routes import camera_routes_bp
from web.routes.prediction_routes import prediction_routes_bp
from web.routes.training_routes import training_routes_bp
from web.routes.visualization_routes import visualization_routes_bp
from web.sockets.realtime import socketio, init_socketio


BASE_DIR = Path(__file__).resolve().parent


# -----------------------------------------------------------------------------
# Instancias globales del sistema
# -----------------------------------------------------------------------------
# La red neuronal se inicializa aquí para que esté disponible en toda la app.
neural_network = NeuralNetwork(
	input_size=Config.INPUT_NODES,
	hidden_size=Config.HIDDEN_NODES,
	output_size=Config.OUTPUT_NODES,
	learning_rate=Config.LEARNING_RATE,
)

# Logger educativo compartido para depuración y reportes.
debug_logger = DebugLogger(
	verbose=Config.DEBUG_MODE,
	log_dir=str(Config.LOGS_FOLDER),
	export_dir=str(Config.EXPORTS_FOLDER),
)

# Entrenador de arranque. Se usa un dataset vacío como contenedor base;
# los datos reales se inyectan desde los módulos de entrenamiento cuando existan.
bootstrap_dataset = (
	np.empty((Config.INPUT_NODES, 0), dtype=float),
	np.empty((Config.OUTPUT_NODES, 0), dtype=float),
)
trainer = Trainer(
	neural_network,
	bootstrap_dataset,
	Config.LEARNING_RATE,
	Config.EPOCHS,
	Config.BATCH_SIZE,
	debug=Config.DEBUG_MODE,
	log_dir=str(Config.LOGS_FOLDER),
	export_dir=str(Config.EXPORTS_FOLDER),
)

# Soporte para capturas desde cámara web.
camera_handler = CameraHandler(camera_index=Config.CAMERA_INDEX)


# -----------------------------------------------------------------------------
# Configuración de Flask
# -----------------------------------------------------------------------------
app = Flask(
	__name__,
	template_folder=str(BASE_DIR / "web" / "templates"),
	static_folder=str(BASE_DIR / "web" / "static"),
	static_url_path="/static",
)
app.config.from_object(Config)
app.secret_key = Config.SECRET_KEY
app.config["UPLOAD_FOLDER"] = str(Config.UPLOAD_FOLDER)
app.config["LOGS_FOLDER"] = str(Config.LOGS_FOLDER)
app.config["EXPORTS_FOLDER"] = str(Config.EXPORTS_FOLDER)
app.config.setdefault("ENV", os.getenv("FLASK_ENV", "development"))

# Estructura de extensiones compartidas para acceso modular.
app.extensions["neural_network"] = neural_network
app.extensions["trainer"] = trainer
app.extensions["debug_logger"] = debug_logger
app.extensions["camera_handler"] = camera_handler


# -----------------------------------------------------------------------------
# Logging global del sistema
# -----------------------------------------------------------------------------
def _configure_logging() -> None:
	"""Configura un log global simple para la aplicación."""
	log_file = Config.LOGS_FOLDER / "app.log"
	log_file.parent.mkdir(parents=True, exist_ok=True)

	if not logging.getLogger().handlers:
		logging.basicConfig(
			level=logging.INFO,
			format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
			handlers=[
				logging.FileHandler(log_file, encoding="utf-8"),
				logging.StreamHandler(),
			],
		)


_configure_logging()
logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Registro de blueprints
# -----------------------------------------------------------------------------
def _register_blueprints(flask_app: Flask) -> None:
	"""Registra blueprints web y API una sola vez."""
	if getattr(flask_app, "_blueprints_registered", False):
		return

	# Blueprints de vistas.
	flask_app.register_blueprint(training_routes_bp, url_prefix="/training")
	flask_app.register_blueprint(prediction_routes_bp, url_prefix="/prediction")
	flask_app.register_blueprint(visualization_routes_bp, url_prefix="/visualization")
	flask_app.register_blueprint(camera_routes_bp, url_prefix="/camera")

	# Blueprints JSON/API.
	flask_app.register_blueprint(training_api_bp, url_prefix="/api/training")
	flask_app.register_blueprint(prediction_api_bp, url_prefix="/api/prediction")
	flask_app.register_blueprint(debug_api_bp, url_prefix="/api/debug")

	flask_app._blueprints_registered = True


def create_app() -> Flask:
	"""
	Crea/configura la app Flask y deja listo SocketIO.

	Se mantiene compatible con `python app.py` y con un patrón tipo factory.
	"""
	_register_blueprints(app)
	init_socketio(app)
	app.extensions.setdefault("active_trainer", trainer)
	app.extensions.setdefault("training_running", False)
	app.extensions.setdefault("training_stop_requested", False)
	app.extensions.setdefault("training_start_time", None)
	app.extensions.setdefault("training_end_time", None)
	app.extensions.setdefault("debug_snapshot", {})
	return app


# -----------------------------------------------------------------------------
# Utilidades internas
# -----------------------------------------------------------------------------
ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "gif", "webp"}


def allowed_image_file(filename: str) -> bool:
	"""Verifica si el archivo subido tiene una extensión de imagen válida."""
	return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS


# -----------------------------------------------------------------------------
# Rutas principales
# -----------------------------------------------------------------------------
@app.route("/")
def index():
	"""Página principal del laboratorio educativo."""
	return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_image():
	"""Recibe imágenes y las guarda en la carpeta de uploads configurada."""
	if "file" not in request.files:
		return jsonify({"success": False, "error": "No se recibió ningún archivo."}), 400

	file = request.files["file"]
	if file.filename == "":
		return jsonify({"success": False, "error": "El nombre del archivo está vacío."}), 400

	if not allowed_image_file(file.filename):
		return jsonify({"success": False, "error": "Formato de imagen no permitido."}), 400

	filename = secure_filename(file.filename)
	upload_path = Config.UPLOAD_FOLDER / filename
	upload_path.parent.mkdir(parents=True, exist_ok=True)
	file.save(upload_path)

	logger.info("Imagen subida: %s", upload_path)
	return jsonify({"success": True, "filename": filename, "path": str(upload_path)})


# -----------------------------------------------------------------------------
# Manejo global de errores
# -----------------------------------------------------------------------------
@app.errorhandler(HTTPException)
def handle_http_exception(error: HTTPException):
	"""Convierte errores HTTP en respuestas JSON consistentes."""
	return jsonify({"success": False, "error": error.description, "status_code": error.code}), error.code


@app.errorhandler(Exception)
def handle_unexpected_exception(error: Exception):
	"""Captura excepciones inesperadas y responde con JSON."""
	logger.exception("Error inesperado en la aplicación")
	return jsonify({"success": False, "error": str(error), "status_code": 500}), 500


# -----------------------------------------------------------------------------
# Punto de entrada
# -----------------------------------------------------------------------------

if __name__ == "__main__":

	create_app()

	print("\n=== RUTAS REGISTRADAS ===")

	for rule in app.url_map.iter_rules():
		print(rule)

	print("=========================\n")

	socketio.run(
		app,
		host=Config.HOST,
		port=Config.PORT,
		debug=False,
		use_reloader=False,
		allow_unsafe_werkzeug=True,
	)

