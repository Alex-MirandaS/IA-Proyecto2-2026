"""
Backpropagation utilities for the educational neural network.

This module performs only gradient-related work:
- delta propagation
- gradient calculations for weights and biases
- storage of intermediate gradients/errors for debugging

Why backpropagation matters:
- It applies the chain rule to measure how the loss changes through each layer.
- Those gradients tell the optimizer how to update weights.
- The optimizer then moves parameters opposite to the gradient direction.

Why transpose is used:
- Weight gradients and propagated errors require switching from input-space
  orientation to output-space orientation.
- For example, if dZ has shape (classes, batch) and A_prev has shape
  (hidden, batch), then dW uses A_prev.T so the matrix multiplication is valid.

Why sigmoid derivatives are required:
- Hidden layers using sigmoid need the local derivative to pass the gradient
  through the activation function.
- Without that derivative, the chain rule would stop at the activation layer.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

try:
    from activations import Activations
except ImportError:
    from neural_network.activations import Activations  # type: ignore

try:
    from loss_functions import categorical_cross_entropy, cross_entropy_derivative
except ImportError:
    from neural_network.loss_functions import categorical_cross_entropy, cross_entropy_derivative  # type: ignore

try:
    from utils.matrix_utils import (
        check_for_nan,
        get_matrix_shape,
        transpose_matrix,
        validate_matrix_multiplication,
    )
except ImportError:
    from matrix_utils import (  # type: ignore
        check_for_nan,
        get_matrix_shape,
        transpose_matrix,
        validate_matrix_multiplication,
    )


class BackPropagation:
    """Compute and store backpropagation deltas, errors, and gradients."""

    def __init__(self) -> None:
        self.gradients: Dict[str, np.ndarray] = {}
        self.deltas: Dict[str, np.ndarray] = {}
        self.intermediate_errors: Dict[str, np.ndarray] = {}
        self.cache: Dict[str, np.ndarray] = {}

    def reset_state(self) -> None:
        """Clear stored gradients, deltas, and intermediate errors."""
        self.gradients.clear()
        self.deltas.clear()
        self.intermediate_errors.clear()
        self.cache.clear()

    @staticmethod
    def _validate_array(name: str, array: np.ndarray) -> None:
        if not isinstance(array, np.ndarray):
            raise TypeError(f"{name} must be a numpy array")
        if check_for_nan(array):
            raise ValueError(f"{name} contains NaN or infinite values")

    @staticmethod
    def _validate_same_shape(name_a: str, a: np.ndarray, name_b: str, b: np.ndarray) -> None:
        if get_matrix_shape(a) != get_matrix_shape(b):
            raise ValueError(
                f"Shape mismatch between {name_a} {get_matrix_shape(a)} and {name_b} {get_matrix_shape(b)}"
            )

    def _store_cache(self, cache: Dict[str, np.ndarray]) -> None:
        """Store a normalized snapshot of the forward-pass cache."""
        self.cache = dict(cache)

    @staticmethod
    def _get_cache_value(cache: Dict[str, np.ndarray], *keys):
        """Return the first non-None cache value for the provided keys."""
        for key in keys:
            if key in cache and cache[key] is not None:
                return cache[key]
        return None

    def calculate_output_delta(self, A_output: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """
        Calculate the output-layer delta.

        For softmax + categorical cross-entropy, the combined gradient simplifies to:
            dZ2 = A_output - Y

        This is the delta that backpropagates from the output layer.
        """
        self._validate_array("A_output", A_output)
        self._validate_array("Y", Y)
        self._validate_same_shape("A_output", A_output, "Y", Y)

        # Store the derivative of the loss with respect to probabilities for debugging.
        self.intermediate_errors["dL_dA_output"] = cross_entropy_derivative(Y, A_output)
        self.intermediate_errors["loss"] = np.array([[categorical_cross_entropy(Y, A_output)]], dtype=float)

        dZ2 = A_output - Y
        self.deltas["dZ2"] = dZ2
        return dZ2

    def calculate_hidden_error(self, W_hidden_output: np.ndarray, dZ2: np.ndarray) -> np.ndarray:
        """
        Propagate the output delta back to the hidden layer.

        Chain rule idea:
        - The hidden layer receives the error from the output layer through the
          transpose of the weight matrix.
        - This converts gradients from output space back into hidden space.
        """
        self._validate_array("W_hidden_output", W_hidden_output)
        self._validate_array("dZ2", dZ2)

        if not validate_matrix_multiplication(transpose_matrix(W_hidden_output), dZ2):
            raise ValueError(
                f"Cannot multiply W_hidden_output.T {transpose_matrix(W_hidden_output).shape} "
                f"with dZ2 {dZ2.shape}"
            )

        dA1 = np.dot(transpose_matrix(W_hidden_output), dZ2)
        self.intermediate_errors["dA1"] = dA1
        return dA1

    def calculate_hidden_delta(self, dA1: np.ndarray, Z_hidden: np.ndarray) -> np.ndarray:
        """
        Apply the sigmoid derivative to the hidden-layer error.

        The chain rule multiplies the propagated error by the local derivative
        of the activation function.
        """
        self._validate_array("dA1", dA1)
        self._validate_array("Z_hidden", Z_hidden)
        self._validate_same_shape("dA1", dA1, "Z_hidden", Z_hidden)

        A_hidden = Activations.sigmoid(Z_hidden)
        dZ1 = dA1 * Activations.sigmoid_derivative(A_hidden)
        self.deltas["dZ1"] = dZ1
        self.intermediate_errors["A_hidden"] = A_hidden
        return dZ1

    def calculate_output_gradients(self, dZ2: np.ndarray, A_hidden: np.ndarray) -> tuple:
        """
        Calculate gradients for the output layer weights and biases.

        Mathematical form:
            dW2 = (1/m) * dZ2 @ A_hidden.T
            db2 = (1/m) * sum(dZ2, axis=1, keepdims=True)
        """
        self._validate_array("dZ2", dZ2)
        self._validate_array("A_hidden", A_hidden)

        if not validate_matrix_multiplication(dZ2, transpose_matrix(A_hidden)):
            raise ValueError(
                f"Cannot multiply dZ2 {dZ2.shape} with A_hidden.T {transpose_matrix(A_hidden).shape}"
            )

        m = dZ2.shape[1]
        dW2 = (1.0 / m) * np.dot(dZ2, transpose_matrix(A_hidden))
        db2 = (1.0 / m) * np.sum(dZ2, axis=1, keepdims=True)

        self.gradients["dW_hidden_output"] = dW2
        self.gradients["db_output"] = db2
        return dW2, db2

    def calculate_hidden_gradients(self, dZ1: np.ndarray, X: np.ndarray) -> tuple:
        """
        Calculate gradients for the hidden layer weights and biases.

        Mathematical form:
            dW1 = (1/m) * dZ1 @ X.T
            db1 = (1/m) * sum(dZ1, axis=1, keepdims=True)
        """
        self._validate_array("dZ1", dZ1)
        self._validate_array("X", X)

        if not validate_matrix_multiplication(dZ1, transpose_matrix(X)):
            raise ValueError(
                f"Cannot multiply dZ1 {dZ1.shape} with X.T {transpose_matrix(X).shape}"
            )

        m = dZ1.shape[1]
        dW1 = (1.0 / m) * np.dot(dZ1, transpose_matrix(X))
        db1 = (1.0 / m) * np.sum(dZ1, axis=1, keepdims=True)

        self.gradients["dW_input_hidden"] = dW1
        self.gradients["db_hidden"] = db1
        return dW1, db1

    def run_backward_pass(
        self,
        cache,
        Y,
        learning_rate: Optional[float] = None,
        W_hidden_output: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Perform the full backward pass and store all intermediate values.

        The learning rate is accepted for compatibility with older code, but
        it is not used here because this module only computes gradients.
        """
        del learning_rate

        self.reset_state()

        if not isinstance(cache, dict):
            raise TypeError("cache must be a dictionary")

        self._store_cache(cache)

        # Accept common cache key variants used across the project.
        X = self._get_cache_value(cache, "X", "x")
        A_output = self._get_cache_value(cache, "A2", "a_output", "A_output")
        A_hidden = self._get_cache_value(cache, "A1", "a_hidden", "A_hidden")
        Z_hidden = self._get_cache_value(cache, "Z1", "z_hidden", "Z_hidden")
        W2 = self._get_cache_value(cache, "W_hidden_output")
        if W2 is None:
            W2 = W_hidden_output

        if X is None or A_output is None or A_hidden is None or Z_hidden is None:
            raise ValueError("cache must contain X, A_hidden, Z_hidden, and A_output")
        if W2 is None:
            raise ValueError("W_hidden_output must be provided either in cache or as an argument")

        self._validate_array("X", X)
        self._validate_array("A_output", A_output)
        self._validate_array("A_hidden", A_hidden)
        self._validate_array("Z_hidden", Z_hidden)
        self._validate_array("W_hidden_output", W2)

        # 1) Output delta: softmax + cross-entropy simplification.
        dZ2 = self.calculate_output_delta(A_output, Y)

        # 2) Output gradients.
        dW2, db2 = self.calculate_output_gradients(dZ2, A_hidden)

        # 3) Hidden error using the transpose of the output weights.
        dA1 = self.calculate_hidden_error(W2, dZ2)

        # 4) Hidden delta using the sigmoid derivative.
        dZ1 = self.calculate_hidden_delta(dA1, Z_hidden)

        # 5) Hidden gradients.
        dW1, db1 = self.calculate_hidden_gradients(dZ1, X)

        gradients = {
            "dW_input_hidden": dW1,
            "db_hidden": db1,
            "dW_hidden_output": dW2,
            "db_output": db2,
        }

        self.gradients.update(gradients)
        return gradients

    # ------------------------------------------------------------------
    # Compatibility wrappers for older code paths
    # ------------------------------------------------------------------
    @staticmethod
    def calculate_output_delta_static(A_output: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return BackPropagation().calculate_output_delta(A_output, Y)

    @staticmethod
    def calculate_hidden_error_static(W_hidden_output: np.ndarray, dZ2: np.ndarray) -> np.ndarray:
        return BackPropagation().calculate_hidden_error(W_hidden_output, dZ2)

    @staticmethod
    def calculate_hidden_delta_static(dA1: np.ndarray, Z_hidden: np.ndarray) -> np.ndarray:
        return BackPropagation().calculate_hidden_delta(dA1, Z_hidden)

    @staticmethod
    def calculate_output_gradient(dZ2: np.ndarray, A_hidden: np.ndarray) -> tuple:
        return BackPropagation().calculate_output_gradients(dZ2, A_hidden)

    @staticmethod
    def calculate_hidden_gradient(dZ1: np.ndarray, X: np.ndarray) -> tuple:
        return BackPropagation().calculate_hidden_gradients(dZ1, X)

    @staticmethod
    def backward_pass(cache, Y, learning_rate, W_hidden_output: np.ndarray = None):
        return BackPropagation().run_backward_pass(cache, Y, learning_rate, W_hidden_output)


# Backward compatibility: keep the historical class name used by the rest of the project.
Backpropagation = BackPropagation


if __name__ == "__main__":
    # Minimal smoke test.
    bp = BackPropagation()
    X = np.random.randn(4, 3)
    A_hidden = Activations.sigmoid(np.random.randn(5, 3))
    Z_hidden = np.random.randn(5, 3)
    A_output = Activations.softmax(np.random.randn(2, 3))
    Y = np.array([[1, 0, 0], [0, 1, 1]], dtype=float)
    W2 = np.random.randn(2, 5)

    cache = {
        "X": X,
        "A1": A_hidden,
        "Z1": Z_hidden,
        "A2": A_output,
        "W_hidden_output": W2,
    }

    grads = bp.run_backward_pass(cache, Y, learning_rate=0.01)
    print("Gradients keys:", list(grads.keys()))
    print("Stored deltas keys:", list(bp.deltas.keys()))
