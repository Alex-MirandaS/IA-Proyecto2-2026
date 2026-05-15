"""Configuración centralizada para el proyecto educativo de red neuronal.

Este módulo solo define valores globales y rutas compartidas.
No contiene lógica de Flask, entrenamiento ni ejecución del sistema.
"""

from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


class Config:
	"""Contenedor único de configuración para importar desde cualquier módulo."""

	# ---------------------------------------------------------------------
	# Configuración Flask
	# ---------------------------------------------------------------------
	# Clave secreta usada por Flask para sesiones, formularios y seguridad.
	SECRET_KEY: str = os.getenv("SECRET_KEY", "dev-secret-key-change-me")

	# Activa o desactiva el modo de depuración de la aplicación.
	DEBUG: bool = False

	# Dirección local donde escuchará la aplicación durante el desarrollo.
	HOST: str = os.getenv("HOST", "127.0.0.1")

	# Puerto de ejecución del servidor Flask.
	PORT: int = int(os.getenv("PORT", "5000"))

	# ---------------------------------------------------------------------
	# Configuración de la red neuronal
	# ---------------------------------------------------------------------
	# Número de entradas por imagen: 28x28 píxeles = 784 valores.
	INPUT_NODES: int = 784

	# Número de neuronas en la capa oculta.
	HIDDEN_NODES: int = 64

	# Número de clases de salida para clasificación.
	OUTPUT_NODES: int = 10

	# Tasa de aprendizaje usada para actualizar los pesos.
	LEARNING_RATE: float = float(os.getenv("LEARNING_RATE", "0.01"))

	# Número de épocas de entrenamiento.
	EPOCHS: int = int(os.getenv("EPOCHS", "100"))

	# Tamaño de lote para entrenamiento por mini-batches.
	BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "32"))

	# ---------------------------------------------------------------------
	# Configuración de imágenes
	# ---------------------------------------------------------------------
	# Dimensiones estándar de las imágenes de entrada.
	IMAGE_WIDTH: int = 28
	IMAGE_HEIGHT: int = 28

	# Índice de cámara por defecto para capturas en tiempo real.
	CAMERA_INDEX: int = int(os.getenv("CAMERA_INDEX", "0"))

	# Carpeta de carga de archivos subidos por el usuario.
	UPLOAD_FOLDER: Path = BASE_DIR / "web" / "static" / "uploads"

	# ---------------------------------------------------------------------
	# Configuración de logs y exportaciones
	# ---------------------------------------------------------------------
	# Carpeta donde se guardarán los registros del sistema.
	LOGS_FOLDER: Path = BASE_DIR / "logs"

	# Carpeta donde se exportarán gráficas, reportes y archivos generados.
	EXPORTS_FOLDER: Path = BASE_DIR / "exports"

	# Modo de depuración general del proyecto.
	DEBUG_MODE: bool = os.getenv("DEBUG_MODE", "true").lower() == "true"

	# ---------------------------------------------------------------------
	# Configuración de visualización
	# ---------------------------------------------------------------------
	# Habilita actualizaciones visuales en tiempo real durante el entrenamiento.
	ENABLE_REALTIME_VISUALIZATION: bool = (
		os.getenv("ENABLE_REALTIME_VISUALIZATION", "true").lower() == "true"
	)

	# Retardo en segundos entre pasos del modo educativo paso a paso.
	STEP_BY_STEP_DELAY: float = float(os.getenv("STEP_BY_STEP_DELAY", "0.5"))

	# Épocas en las que se guardarán pesos para su comparación visual.
	SAVE_WEIGHT_EPOCHS = [1, 50, 100]

	# ---------------------------------------------------------------------
	# Configuración SocketIO
	# ---------------------------------------------------------------------
	# Orígenes permitidos para conexiones en tiempo real.
	SOCKET_CORS_ALLOWED_ORIGINS = os.getenv("SOCKET_CORS_ALLOWED_ORIGINS", "*")

	# Modo asíncrono para SocketIO; se deja flexible según el entorno.
	SOCKET_ASYNC_MODE: str = os.getenv("SOCKET_ASYNC_MODE", "threading")

	# ---------------------------------------------------------------------
	# Creación automática de carpetas necesarias
	# ---------------------------------------------------------------------
	# Se crean al cargar el módulo para asegurar que existan antes de usarse.
	for folder in (LOGS_FOLDER, EXPORTS_FOLDER, UPLOAD_FOLDER):
		folder.mkdir(parents=True, exist_ok=True)


# Alias útil para importar directamente si se prefiere.
config = Config

