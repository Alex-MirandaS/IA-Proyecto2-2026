"""
Parameter-update utilities for the educational neural network.

This module handles only one job: apply gradient descent updates.

Key ideas:
- Gradient descent moves parameters in the opposite direction of the gradient.
- The learning rate controls the size of each update step.
- If the learning rate is too large, training can diverge.
- If it is too small, learning becomes very slow.

The module is intentionally small and focused so that backpropagation can
compute gradients while the optimizer only applies them.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

try:
    from utils.matrix_utils import check_for_nan, get_matrix_shape
except ImportError:
    from matrix_utils import check_for_nan, get_matrix_shape  # type: ignore


class GradientDescentOptimizer:
    """Simple gradient descent optimizer for educational use."""

    def __init__(self, learning_rate: float = 0.01) -> None:
        self.learning_rate = float(learning_rate)

    def set_learning_rate(self, learning_rate: float) -> None:
        """Update the learning rate used for future parameter updates."""
        self.learning_rate = float(learning_rate)

    @staticmethod
    def _validate_parameter_update(parameter: np.ndarray, gradient: np.ndarray, parameter_name: str) -> None:
        """Validate that a parameter and its gradient are compatible."""
        if not isinstance(parameter, np.ndarray):
            raise TypeError(f"{parameter_name} must be a numpy array")
        if not isinstance(gradient, np.ndarray):
            raise TypeError(f"{parameter_name} gradient must be a numpy array")

        if get_matrix_shape(parameter) != get_matrix_shape(gradient):
            raise ValueError(
                f"Shape mismatch for {parameter_name}: "
                f"parameter shape {get_matrix_shape(parameter)} vs gradient shape {get_matrix_shape(gradient)}"
            )

        if check_for_nan(parameter):
            raise ValueError(f"{parameter_name} contains NaN or infinite values before update")
        if check_for_nan(gradient):
            raise ValueError(f"{parameter_name} gradient contains NaN or infinite values")

    def update_weights(
        self,
        weights: np.ndarray,
        dweights: np.ndarray,
        learning_rate: Optional[float] = None,
    ) -> np.ndarray:
        """
        Update a weight matrix using gradient descent.

        Mathematical rule:
            W_new = W_old - α * dW

        Why subtract the gradient?
        - The gradient points toward the direction of steepest increase.
        - Subtracting it moves parameters downhill, reducing the loss.
        """
        lr = self.learning_rate if learning_rate is None else float(learning_rate)
        self._validate_parameter_update(weights, dweights, "weights")
        return weights - lr * dweights

    def update_biases(
        self,
        biases: np.ndarray,
        dbiases: np.ndarray,
        learning_rate: Optional[float] = None,
    ) -> np.ndarray:
        """
        Update a bias vector using gradient descent.

        Mathematical rule:
            b_new = b_old - α * db
        """
        lr = self.learning_rate if learning_rate is None else float(learning_rate)
        self._validate_parameter_update(biases, dbiases, "biases")
        return biases - lr * dbiases

    def apply_gradients(
        self,
        weights: np.ndarray,
        biases: np.ndarray,
        dweights: np.ndarray,
        dbiases: np.ndarray,
        learning_rate: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Update weights and biases in one step."""
        updated_weights = self.update_weights(weights, dweights, learning_rate)
        updated_biases = self.update_biases(biases, dbiases, learning_rate)
        return updated_weights, updated_biases

    @staticmethod
    def update_parameters(
        weights: np.ndarray,
        biases: np.ndarray,
        dweights: np.ndarray,
        dbiases: np.ndarray,
        learning_rate: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convenience wrapper for updating a parameter pair with a fixed learning rate."""
        optimizer = GradientDescentOptimizer(learning_rate)
        return optimizer.apply_gradients(weights, biases, dweights, dbiases)


class Optimizer:
    """Backward-compatible wrapper for older project code."""

    @staticmethod
    def update_weights(*args):
        """
        Compatibility wrapper.

        Supported call styles:
        - update_weights(weights, dweights, learning_rate)
        - update_weights(weights, biases, dweights, dbiases, learning_rate)
        """
        if len(args) == 3:
            weights, dweights, learning_rate = args
            return GradientDescentOptimizer(learning_rate).update_weights(weights, dweights)

        if len(args) == 5:
            weights, biases, dweights, dbiases, learning_rate = args
            return GradientDescentOptimizer(learning_rate).apply_gradients(
                weights,
                biases,
                dweights,
                dbiases,
            )

        raise TypeError(
            "update_weights expects either (weights, dweights, learning_rate) "
            "or (weights, biases, dweights, dbiases, learning_rate)"
        )

    @staticmethod
    def update_biases(biases: np.ndarray, dbiases: np.ndarray, learning_rate: float):
        """Compatibility wrapper for bias-only updates."""
        return GradientDescentOptimizer(learning_rate).update_biases(biases, dbiases)

    @staticmethod
    def apply_gradients(
        weights: np.ndarray,
        biases: np.ndarray,
        dweights: np.ndarray,
        dbiases: np.ndarray,
        learning_rate: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compatibility wrapper for pair updates."""
        return GradientDescentOptimizer(learning_rate).apply_gradients(
            weights,
            biases,
            dweights,
            dbiases,
        )


if __name__ == "__main__":
    # Small demonstration of how gradient descent moves parameters.
    optimizer = GradientDescentOptimizer(learning_rate=0.1)

    W = np.array([[1.0, -2.0], [0.5, 3.0]])
    b = np.array([[0.2], [-0.1]])
    dW = np.array([[0.4, -0.2], [0.1, 0.3]])
    db = np.array([[0.05], [-0.02]])

    W_updated = optimizer.update_weights(W, dW)
    b_updated = optimizer.update_biases(b, db)

    print("Original W:\n", W)
    print("Updated W:\n", W_updated)
    print("Original b:\n", b)
    print("Updated b:\n", b_updated)
