"""
Activation functions for the educational neural network.

This module contains only activation functions and their derivatives.

Why activations are necessary:
- Without a non-linear activation, a neural network would behave like a
  single linear model, even if it has multiple layers.
- Non-linearity allows the model to learn complex patterns.
- Softmax turns raw scores into probabilities for multi-class classification.
- Sigmoid derivatives are used in backpropagation to measure how much a
  neuron should change to reduce the loss.
"""

from __future__ import annotations

import numpy as np

try:
    from utils.math_utils import clip_values
except ImportError:
    from math_utils import clip_values  # type: ignore


class Activations:
    """Activation functions and derivatives used throughout the project."""

    @staticmethod
    def sigmoid(Z):
        """
        Sigmoid activation.

        Produces values in the interval (0, 1), which is useful when a layer
        needs a smooth bounded output.
        """
        Z = clip_values(Z, -500, 500)
        return 1.0 / (1.0 + np.exp(-Z))

    @staticmethod
    def sigmoid_derivative(A):
        """
        Derivative of sigmoid.

        In backpropagation we use the already-computed sigmoid output `A`:
            sigmoid'(z) = A * (1 - A)

        This derivative tells us how strongly the loss changes when the
        neuron's pre-activation changes.
        """
        A = clip_values(A, 0.0, 1.0)
        return A * (1.0 - A)

    @staticmethod
    def relu(Z):
        """
        ReLU activation.

        ReLU keeps positive values and sets negative values to zero.
        This simple non-linearity helps hidden layers learn sparse, useful
        representations and avoids some vanishing-gradient issues.
        """
        Z = clip_values(Z, -500, 500)
        return np.maximum(0.0, Z)

    @staticmethod
    def relu_derivative(Z):
        """
        Derivative of ReLU.

        The gradient is 1 for positive inputs and 0 otherwise.
        That means active neurons keep receiving gradient signal, while
        inactive neurons do not contribute to the update.
        """
        Z = clip_values(Z, -500, 500)
        return (Z > 0).astype(float)

    @staticmethod
    def softmax(Z):
        """
        Softmax activation for multi-class output layers.

        Softmax converts raw logits into probabilities that sum to 1 for each
        sample, making the output interpretable as class probabilities.
        """
        Z = clip_values(Z, -500, 500)
        Z_shifted = Z - np.max(Z, axis=0, keepdims=True)
        exp_Z = np.exp(Z_shifted)
        return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)


if __name__ == "__main__":
    # Small demonstration of the core activations.
    Z = np.array([[-2.0, -1.0, 0.0, 1.0, 2.0]])

    sigmoid_out = Activations.sigmoid(Z)
    relu_out = Activations.relu(Z)
    softmax_out = Activations.softmax(np.array([[1.0], [2.0], [3.0]]))

    print("sigmoid:", sigmoid_out)
    print("sigmoid_derivative:", Activations.sigmoid_derivative(sigmoid_out))
    print("relu:", relu_out)
    print("relu_derivative:", Activations.relu_derivative(Z))
    print("softmax:\n", softmax_out)
