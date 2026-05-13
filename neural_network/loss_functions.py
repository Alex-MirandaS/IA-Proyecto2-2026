"""
Loss functions for the educational neural network.

This module contains only loss calculations and their derivatives.

Why loss functions matter:
- A loss function measures how far the model's predictions are from the
  expected answers.
- Training tries to minimize this value.
- The derivative of the loss is required for backpropagation so the network
  knows how to adjust its parameters.

Why cross-entropy is used with softmax:
- Softmax converts logits into probabilities.
- Cross-entropy measures how well those probabilities match the true labels.
- Together they give a stable and efficient gradient for classification.
"""

from __future__ import annotations

from typing import Union, Tuple

import numpy as np

try:
    from utils.math_utils import safe_log, clip_values
except ImportError:
    from math_utils import safe_log, clip_values  # type: ignore


ArrayLike = Union[np.ndarray, list]


def _as_array(values: ArrayLike, dtype=np.float64) -> np.ndarray:
    return np.asarray(values, dtype=dtype)


def _is_one_hot_by_columns(matrix: np.ndarray) -> bool:
    """Return True if each column sums to 1, typical for class-first batches."""
    return matrix.ndim == 2 and np.allclose(np.sum(matrix, axis=0), 1.0)


def _is_one_hot_by_rows(matrix: np.ndarray) -> bool:
    """Return True if each row sums to 1, typical for row-major batches."""
    return matrix.ndim == 2 and np.allclose(np.sum(matrix, axis=1), 1.0)


def _to_class_first(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Normalize supported 2D batch layouts into class-first shape `(num_classes, m)`.

    The project uses class-first tensors in the neural network code, but this
    helper also accepts row-major inputs for compatibility with older examples.
    """
    if y_pred.ndim != 2:
        raise ValueError("y_pred must be a 2D array of class probabilities")

    # Already class-first: one probability vector per column.
    if y_true.ndim == 2 and y_true.shape == y_pred.shape:
        if _is_one_hot_by_columns(y_true) or _is_one_hot_by_columns(y_pred):
            return y_true, y_pred, "class_first"
        if _is_one_hot_by_rows(y_true) or _is_one_hot_by_rows(y_pred):
            return y_true.T, y_pred.T, "row_first"

    # Fallback: prefer class-first when it matches the number of samples.
    if y_true.ndim == 2 and y_true.shape == y_pred.shape:
        return y_true, y_pred, "class_first"

    raise ValueError("Unable to infer batch orientation from y_true and y_pred")


def categorical_cross_entropy(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    epsilon: float = 1e-12,
) -> float:
    """
    Calculate categorical cross-entropy.

    Educational note:
    - This loss is ideal for multi-class classification.
    - When paired with softmax, it encourages the correct class probability
      to increase while the others decrease.
    """
    y_pred_arr = clip_values(_as_array(y_pred), epsilon, 1.0)
    y_true_arr = _as_array(y_true)

    # Case 1: labels are integer class indices.
    if y_true_arr.ndim == 1 or (y_true_arr.ndim == 2 and y_true_arr.shape[0] == 1):
        if y_pred_arr.ndim != 2:
            raise ValueError("y_pred must have shape (num_classes, m) or (m, num_classes)")

        class_indices = y_true_arr.flatten().astype(int)

        # Prefer class-first layout used by the neural network modules.
        if y_pred_arr.shape[1] == class_indices.shape[0]:
            probs = y_pred_arr[class_indices, np.arange(class_indices.shape[0])]
        elif y_pred_arr.shape[0] == class_indices.shape[0]:
            probs = y_pred_arr[np.arange(class_indices.shape[0]), class_indices]
        else:
            raise ValueError("Number of labels must match the number of samples in y_pred")

        return float(-np.mean(safe_log(probs, epsilon=epsilon)))

    # Case 2: labels are one-hot or probability distributions.
    if y_true_arr.ndim != 2:
        raise ValueError("y_true must be either integer labels or a 2D one-hot matrix")

    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError("y_true and y_pred must have the same shape for one-hot inputs")

    y_true_cf, y_pred_cf, _orientation = _to_class_first(y_true_arr, y_pred_arr)
    loss = -np.sum(y_true_cf * safe_log(y_pred_cf, epsilon=epsilon)) / y_true_cf.shape[1]
    return float(loss)


def cross_entropy_derivative(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """
    Derivative of categorical cross-entropy with respect to the predicted probabilities.

    Why derivatives are needed:
    - Backpropagation uses derivatives to know how each parameter should change.
    - The gradient points in the direction of steepest increase, so we update
      parameters in the opposite direction.
    """
    y_pred_arr = clip_values(_as_array(y_pred), epsilon, 1.0)
    y_true_arr = _as_array(y_true)

    # Integer labels: build a one-hot target in the same orientation as y_pred.
    if y_true_arr.ndim == 1 or (y_true_arr.ndim == 2 and y_true_arr.shape[0] == 1):
        if y_pred_arr.ndim != 2:
            raise ValueError("y_pred must be a 2D probability matrix")

        class_indices = y_true_arr.flatten().astype(int)
        num_samples = class_indices.shape[0]

        if y_pred_arr.shape[1] == num_samples:
            y_true_one_hot = np.zeros_like(y_pred_arr)
            y_true_one_hot[class_indices, np.arange(num_samples)] = 1.0
            return -y_true_one_hot / y_pred_arr

        if y_pred_arr.shape[0] == num_samples:
            y_true_one_hot = np.zeros_like(y_pred_arr)
            y_true_one_hot[np.arange(num_samples), class_indices] = 1.0
            return -y_true_one_hot / y_pred_arr

        raise ValueError("Number of labels must match the number of samples in y_pred")

    if y_true_arr.ndim != 2:
        raise ValueError("y_true must be either integer labels or a 2D one-hot matrix")

    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError("y_true and y_pred must have the same shape for one-hot inputs")

    y_true_cf, y_pred_cf, orientation = _to_class_first(y_true_arr, y_pred_arr)
    derivative_cf = -y_true_cf / y_pred_cf
    return derivative_cf if orientation == "class_first" else derivative_cf.T


def mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """
    Calculate the mean squared error.

    Educational note:
    - MSE measures the average squared difference between prediction and target.
    - It is often used for regression problems.
    """
    y_true_arr = _as_array(y_true)
    y_pred_arr = _as_array(y_pred)

    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError("y_true and y_pred must have the same shape for MSE")

    return float(np.mean((y_pred_arr - y_true_arr) ** 2))


def mse_derivative(y_true: ArrayLike, y_pred: ArrayLike) -> np.ndarray:
    """
    Derivative of mean squared error with respect to predictions.

    For MSE = mean((y_pred - y_true)^2), the derivative is:
        2 * (y_pred - y_true) / N
    where N is the number of elements.
    """
    y_true_arr = _as_array(y_true)
    y_pred_arr = _as_array(y_pred)

    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError("y_true and y_pred must have the same shape for MSE")

    return 2.0 * (y_pred_arr - y_true_arr) / y_true_arr.size


# ----------------------------------------------------------------------
# Compatibility aliases used elsewhere in the project
# ----------------------------------------------------------------------
cross_entropy_loss = categorical_cross_entropy
cross_entropy = categorical_cross_entropy


if __name__ == "__main__":
    # Small smoke test for manual verification.
    y_pred = np.array([[0.1, 0.7, 0.2], [0.8, 0.2, 0.1], [0.1, 0.1, 0.7]])
    y_true_idx = np.array([1, 0, 2])
    y_true_oh = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])

    print("categorical_cross_entropy (indices):", categorical_cross_entropy(y_true_idx, y_pred))
    print("categorical_cross_entropy (one-hot):", categorical_cross_entropy(y_true_oh, y_pred))
    print("cross_entropy_derivative:\n", cross_entropy_derivative(y_true_oh, y_pred))

    y_true_reg = np.array([[1.0], [2.0], [3.0]])
    y_pred_reg = np.array([[1.1], [1.9], [2.8]])
    print("mean_squared_error:", mean_squared_error(y_true_reg, y_pred_reg))
    print("mse_derivative:\n", mse_derivative(y_true_reg, y_pred_reg))
