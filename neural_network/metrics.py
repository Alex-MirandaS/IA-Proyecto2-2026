"""
Módulo de métricas y estadísticas de predicción.

Este módulo se enfoca únicamente en evaluación y análisis de predicciones.
No contiene funciones de pérdida de entrenamiento; esas viven en
`neural_network/loss_functions.py`.

Integración con `utils/math_utils.py`:
- Reutiliza la lógica de exactitud para mantener consistencia con el resto
  del proyecto educativo.
"""

import numpy as np

try:
    from utils.math_utils import calculate_accuracy as math_accuracy
except ImportError:
    from math_utils import calculate_accuracy as math_accuracy  # type: ignore


def _to_class_indices(values):
    """Convert one-hot arrays or label vectors to class indices."""
    arr = np.asarray(values)

    if arr.ndim == 1:
        return arr.astype(int)

    if arr.ndim == 2:
        if arr.shape[0] == 1:
            return arr.flatten().astype(int)
        return np.argmax(arr, axis=0)

    raise ValueError("Unsupported label format")


class Metrics:
    """Evaluation metrics and prediction statistics for the neural network."""

    @staticmethod
    def accuracy(predictions, targets):
        """
        Compute classification accuracy.

        How accuracy is computed:
        - Convert predicted probabilities into class labels using `argmax`.
        - Convert targets into class labels if they are one-hot encoded.
        - Accuracy = correct predictions / total predictions.

        This is the simplest global metric for digit classification.
        """
        try:
            acc = float(math_accuracy(predictions, targets))
        except Exception:
            return 0.0

        # Guard against NaN or infinite values
        if not np.isfinite(acc):
            return 0.0
        return acc

    @staticmethod
    def prediction_confidence(predictions):
        """
        Measure prediction confidence.

        Confidence is usually the maximum probability assigned by softmax for
        each sample. High confidence means the model is strongly favoring one
        class; low confidence means the prediction is uncertain.

        Returns:
            dict with:
              - predicted_classes: class indices
              - confidences: max probability per sample
              - mean_confidence: average confidence across samples
        """
        preds = np.asarray(predictions)

        if preds.ndim == 1:
            predicted_classes = preds.astype(int)
            confidences = np.ones(predicted_classes.shape[0], dtype=float)
        else:
            predicted_classes = np.argmax(preds, axis=0)
            confidences = np.max(preds, axis=0)

        return {
            "predicted_classes": predicted_classes,
            "confidences": confidences,
            "mean_confidence": float(np.mean(confidences)) if confidences.size else 0.0,
        }

    @staticmethod
    def compare_predictions(predictions, targets):
        """
        Compare predicted classes with true labels.

        Classification correctness is determined by checking whether each
        predicted class matches the corresponding target label.

        Returns:
            dict with accuracy, correct count, incorrect count, mismatched indices,
            predicted labels and true labels.
        """
        pred_classes = _to_class_indices(predictions)
        true_classes = _to_class_indices(targets)

        if pred_classes.shape[0] != true_classes.shape[0]:
            raise ValueError(
                f"predictions and targets must have the same number of samples: "
                f"{pred_classes.shape[0]} vs {true_classes.shape[0]}"
            )

        matches = pred_classes == true_classes
        mismatched_indices = np.where(~matches)[0]

        return {
            "accuracy": float(np.mean(matches)) if matches.size else 0.0,
            "correct": int(np.sum(matches)),
            "incorrect": int(np.sum(~matches)),
            "mismatched_indices": mismatched_indices,
            "predicted_labels": pred_classes,
            "true_labels": true_classes,
        }

    # ------------------------------------------------------------------
    # Compatibility helpers for older code paths in the project
    # ------------------------------------------------------------------
    @staticmethod
    def calculate_prediction(predictions):
        """Compatibility alias: return predicted class indices."""
        return Metrics.prediction_confidence(predictions)["predicted_classes"]

    @staticmethod
    def calculate_accuracy(predictions, targets):
        """Compatibility alias for `accuracy()`."""
        return Metrics.accuracy(predictions, targets)

    @staticmethod
    def confusion_matrix(predictions, targets, num_classes=10):
        """
        Compute a confusion matrix for compatibility and inspection.

        Rows = true labels, columns = predicted labels.
        """
        pred_classes = _to_class_indices(predictions)
        true_classes = _to_class_indices(targets)

        cm = np.zeros((num_classes, num_classes), dtype=int)
        for t, p in zip(true_classes, pred_classes):
            cm[t, p] += 1
        return cm

    @staticmethod
    def precision_recall_f1(predictions, targets, num_classes=10):
        """
        Compute precision, recall, and F1 per class.

        Kept for compatibility with existing code, but the module's primary
        focus remains evaluation and prediction statistics.
        """
        cm = Metrics.confusion_matrix(predictions, targets, num_classes)

        precision_list = []
        recall_list = []
        f1_list = []

        for i in range(num_classes):
            tp = cm[i, i]
            fp = np.sum(cm[:, i]) - tp
            fn = np.sum(cm[i, :]) - tp

            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * (precision * recall) / (precision + recall + 1e-8)

            precision_list.append(precision)
            recall_list.append(recall)
            f1_list.append(f1)

        return {
            "precision": np.array(precision_list),
            "recall": np.array(recall_list),
            "f1": np.array(f1_list),
        }
