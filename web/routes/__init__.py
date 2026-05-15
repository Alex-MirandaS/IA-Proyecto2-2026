"""Exporta los blueprints de rutas web.

Se exponen los nombres nuevos y alias compatibles con la versión anterior.
"""

from .training_routes import training_routes_bp
from .prediction_routes import prediction_routes_bp
from .visualization_routes import visualization_routes_bp
from .camera_routes import camera_routes_bp

# Alias de compatibilidad para código existente.
training_bp = training_routes_bp
prediction_bp = prediction_routes_bp
visualization_bp = visualization_routes_bp
camera_bp = camera_routes_bp

__all__ = [
	"training_routes_bp",
	"prediction_routes_bp",
	"visualization_routes_bp",
	"camera_routes_bp",
	"training_bp",
	"prediction_bp",
	"visualization_bp",
	"camera_bp",
]

