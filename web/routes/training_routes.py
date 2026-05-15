"""
Rutas de entrenamiento para la interfaz educativa de la red neuronal.
...
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from flask import Blueprint, render_template, jsonify, request, current_app
import zipfile
import tempfile
import os
from PIL import Image
import numpy as np

try:
    from training.trainer import Trainer
    from training.training_history import TrainingHistory
    from neural_network.network import NeuralNetwork
    from visualization.loss_graph import LossGraph
except ImportError:
    from trainer import Trainer  # type: ignore
    from training_history import TrainingHistory  # type: ignore
    from network import NeuralNetwork  # type: ignore
    from loss_graph import LossGraph  # type: ignore


training_routes_bp = Blueprint(
    "training_routes",
    __name__,
    template_folder="../templates",
    static_folder="../static",
)


def _json_ok(data: Dict[str, Any]) -> Any:
    return jsonify({"success": True, "data": data})


def _json_error(message: str, code: int = 400) -> Any:
    return jsonify({"success": False, "error": message}), code


def _get_active_trainer() -> Optional[Trainer]:
    return current_app.extensions.get("active_trainer") or current_app.extensions.get("trainer")


def _get_network() -> Optional[NeuralNetwork]:
    return current_app.extensions.get("neural_network")


def _get_loss_graph() -> Optional[LossGraph]:
    return current_app.extensions.get("loss_graph")


def _emit_socketio_event(event_name: str, payload: Dict[str, Any]) -> None:
    try:
        from web.sockets.realtime import socketio
        socketio.emit(event_name, payload)
    except ImportError:
        try:
            from sockets.realtime import socketio  # type: ignore
            socketio.emit(event_name, payload)
        except Exception:
            pass


@training_routes_bp.route("/", methods=["GET"])
def training_page():
    try:
        return render_template("training.html")
    except Exception as exc:
        current_app.logger.exception("Error renderizando training.html")
        return _json_error(f"Error al cargar la página: {exc}", 500)


# ============================================================
# FIX PRINCIPAL: upload_dataset corregido
# ============================================================
@training_routes_bp.route("/upload-dataset", methods=["POST"])
def upload_dataset():
    try:
        if "dataset_zip" not in request.files:
            return _json_error("No se recibió archivo 'dataset_zip'", 400)

        file = request.files["dataset_zip"]
        filename = file.filename or ""

        if not filename.lower().endswith(".zip"):
            return _json_error("El archivo debe tener extensión .zip", 400)

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, "upload.zip")
            file.save(zip_path)

            print("\n📦 ZIP guardado en:", zip_path)

            try:
                with zipfile.ZipFile(zip_path, "r") as z:
                    z.extractall(tmpdir)
            except zipfile.BadZipFile:
                return _json_error("ZIP inválido o corrupto", 400)

            # ======================================================
            # DEBUG: estructura real del ZIP
            # ======================================================
            print("\n📂 Contenido raíz del ZIP:")
            print(os.listdir(tmpdir))

            root_candidates = [
                os.path.join(tmpdir, d)
                for d in os.listdir(tmpdir)
                if os.path.isdir(os.path.join(tmpdir, d))
            ]

            print("\n📁 Carpetas raíz detectadas:", root_candidates)

            if len(root_candidates) == 1:
                dataset_root = root_candidates[0]
            else:
                dataset_root = tmpdir

            print("📍 Dataset root seleccionado:", dataset_root)
            print("📂 Contenido dataset_root:", os.listdir(dataset_root))

            label_dirs = [
                os.path.join(dataset_root, d)
                for d in os.listdir(dataset_root)
                if os.path.isdir(os.path.join(dataset_root, d)) and d.isdigit()
            ]

            print("\n🏷️ Carpetas de clases detectadas:", label_dirs)

            if not label_dirs:
                return _json_error("ZIP vacío o sin carpetas de clases", 400)

            from image_processing.preprocessing import preprocess_image

            samples = []
            labels_found = set()
            total_images = 0
            errors = 0

            for d in label_dirs:
                label_name = os.path.basename(d)

                try:
                    label_int = int(label_name)
                except Exception:
                    continue

                labels_found.add(label_int)

                for root, _, files in os.walk(d):
                    for fname in files:
                        fpath = os.path.join(root, fname)

                        try:
                            with Image.open(fpath) as img:
                                # Ensure consistent color mode
                                img = img.convert("RGB")
                                arr = np.asarray(img)
                                print(f"Processing image: {fpath} | raw shape: {arr.shape} | dtype: {arr.dtype}")
                                vec = preprocess_image(arr)
                                vec = np.asarray(vec)
                                print(f"Preprocessed vector shape: {vec.shape} | dtype: {vec.dtype} | min/max: {np.min(vec):.6f}/{np.max(vec):.6f}")

                                # Ensure vector is valid
                                if vec.size == 0 or vec.shape not in ((784,), (784, 1), (1, 784)):
                                    raise ValueError(f"Invalid preprocessed vector shape: {vec.shape}")

                                samples.append((label_int, vec))
                                total_images += 1

                        except Exception as e:
                            errors += 1
                            current_app.logger.debug(f"Imagen inválida: {fpath} | error: {e}")

            print(f"\n📊 Total imágenes válidas: {total_images}")
            print(f"⚠️ Errores: {errors}")

            if total_images == 0:
                return _json_error("No se pudieron procesar imágenes válidas", 400)

            labels_list = sorted(list(labels_found))
            label_to_index = {lab: idx for idx, lab in enumerate(labels_list)}

            vectors = [s[1] for s in samples]

            print(f"Samples collected: {len(samples)} | total_images counter: {total_images}")

            if len(vectors) == 0:
                return _json_error("No se encontraron imágenes válidas en el ZIP después del preprocesado.", 400)

            # Stack columns into shape (784, n_samples)
            try:
                X = np.column_stack([np.asarray(v).reshape(784,) for v in vectors])
            except Exception as e:
                current_app.logger.exception("Error construyendo matriz X desde vectores preprocesados")
                return _json_error(f"Error construyendo matriz X: {e}", 500)

            n_samples = X.shape[1]
            n_classes = len(labels_list)

            Y = np.zeros((n_classes, n_samples), dtype=float)

            for col_idx, (lab, _) in enumerate(samples):
                row = label_to_index.get(lab)
                if row is not None:
                    Y[row, col_idx] = 1.0

            # Use consistent keys expected by Trainer: 'X_train' and 'Y_train'
            current_app.extensions["training_dataset"] = {
                "X_train": X,
                "Y_train": Y,
                "labels": labels_list,
                "total_images": int(total_images),
                "total_classes": int(n_classes),
            }

            print("\n✅ Dataset cargado correctamente")
            print("Clases:", labels_list)

            return _json_ok({
                "dataset_loaded": True,
                "total_images": int(total_images),
                "total_classes": int(n_classes),
                "labels_detected": labels_list,
            })

    except Exception as exc:
        current_app.logger.exception("Error procesando upload-dataset")
        return _json_error(f"Error procesando dataset: {exc}", 500)


@training_routes_bp.route("/start", methods=["POST"])
def start_training_compat():
    """Alias compatible para frontend antiguo que usa /training/start."""
    from web.api.training_api import start_training
    return start_training()


@training_routes_bp.route("/status", methods=["GET"])
def training_status_compat():
    """Alias compatible para frontend antiguo que usa /training/status."""
    from web.api.training_api import training_status
    return training_status()