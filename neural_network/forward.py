"""
Forward propagation module for the educational neural network.

This module only performs forward propagation:
- weighted sums (Z = W @ A_prev + b)
- activation application
- layer-by-layer propagation
- caching intermediate values for backpropagation/debugging

Educational summary:
- Weighted sums combine neuron inputs using learnable weights.
- Activations add non-linearity so the network can learn complex patterns.
- Layer propagation means the output of one layer becomes the input of the next.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    from activations import Activations
except ImportError:
    from neural_network.activations import Activations  # type: ignore

try:
    from layers import DenseLayer
except ImportError:
    from neural_network.layers import DenseLayer  # type: ignore

try:
    from utils.matrix_utils import check_for_nan, get_matrix_shape, validate_matrix_multiplication
except ImportError:
    from matrix_utils import check_for_nan, get_matrix_shape, validate_matrix_multiplication  # type: ignore


class ForwardPropagation:
    """Forward-pass helper with cache storage for debugging and backpropagation."""

    def __init__(self) -> None:
        self.weighted_sums: Dict[str, np.ndarray] = {}
        self.activations: Dict[str, np.ndarray] = {}
        self.cache: Dict[str, np.ndarray] = {}

    def reset_state(self) -> None:
        """Clear cached forward-pass values."""
        self.weighted_sums.clear()
        self.activations.clear()
        self.cache.clear()

    @staticmethod
    def _validate_array(name: str, value: np.ndarray) -> None:
        if not isinstance(value, np.ndarray):
            raise TypeError(f"{name} must be a numpy array")
        if check_for_nan(value):
            raise ValueError(f"{name} contains NaN or infinite values")

    @staticmethod
    def _validate_layer_params(layer_name: str, weights: np.ndarray, biases: np.ndarray) -> None:
        if weights.ndim != 2:
            raise ValueError(f"{layer_name} weights must be 2D, received shape {weights.shape}")
        if biases.ndim != 2:
            raise ValueError(f"{layer_name} biases must be 2D, received shape {biases.shape}")
        if biases.shape[1] != 1:
            raise ValueError(f"{layer_name} biases must have shape (neurons, 1), received {biases.shape}")
        if biases.shape[0] != weights.shape[0]:
            raise ValueError(
                f"{layer_name} bias/weight mismatch: bias rows {biases.shape[0]} vs weight rows {weights.shape[0]}"
            )

    def propagate_layer(
        self,
        input_activations: np.ndarray,
        weights: np.ndarray,
        biases: np.ndarray,
        activation_fn,
        layer_name: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Propagate one dense layer.

        Mathematical flow:
        1. Weighted sum: Z = W @ A_prev + b
        2. Activation:   A = activation(Z)

        Why dimensions matter:
        - W must have shape (neurons_current, neurons_prev)
        - A_prev must have shape (neurons_prev, batch_size)
        - So W @ A_prev becomes (neurons_current, batch_size)
        """
        self._validate_array("input_activations", input_activations)
        self._validate_array("weights", weights)
        self._validate_array("biases", biases)
        self._validate_layer_params(layer_name, weights, biases)

        if not validate_matrix_multiplication(weights, input_activations):
            raise ValueError(
                f"Invalid multiplication at {layer_name}: "
                f"weights {get_matrix_shape(weights)} and input {get_matrix_shape(input_activations)}"
            )

        z_values = np.dot(weights, input_activations) + biases
        a_values = activation_fn(z_values) if activation_fn is not None else z_values

        self.weighted_sums[layer_name] = z_values
        self.activations[layer_name] = a_values
        return z_values, a_values

    def full_forward_pass(
        self,
        X: np.ndarray,
        W_input_hidden: np.ndarray,
        b_hidden: np.ndarray,
        W_hidden_output: np.ndarray,
        b_output: np.ndarray,
        hidden_activation: str = "sigmoid",
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Forward pass for a 2-layer network (input->hidden->output).

        Hidden layer activation:
        - supports sigmoid or ReLU

        Output layer activation:
        - always softmax for class probabilities
        """
        self.reset_state()
        self._validate_array("X", X)

        hidden_name = hidden_activation.lower()
        if hidden_name == "sigmoid":
            hidden_fn = Activations.sigmoid
        elif hidden_name == "relu":
            hidden_fn = Activations.relu
        else:
            raise ValueError("hidden_activation must be 'sigmoid' or 'relu'")

        z_hidden, a_hidden = self.propagate_layer(
            X,
            W_input_hidden,
            b_hidden,
            hidden_fn,
            layer_name="hidden",
        )

        z_output, a_output = self.propagate_layer(
            a_hidden,
            W_hidden_output,
            b_output,
            Activations.softmax,
            layer_name="output",
        )

        # Compatibility cache keys used by trainer/backprop/debug modules.
        self.cache = {
            "X": X,
            "z_hidden": z_hidden,
            "a_hidden": a_hidden,
            "z_output": z_output,
            "a_output": a_output,
            "W_hidden_output": W_hidden_output,
            # Compatibility aliases
            "Z1": z_hidden,
            "A1": a_hidden,
            "Z2": z_output,
            "A2": a_output,
        }
        return a_output, self.cache

    def forward_with_layers(self, X: np.ndarray, layers: Iterable[DenseLayer]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Generic layer-by-layer forward pass using DenseLayer instances.

        The final layer is forced to softmax output to keep classification
        probabilities valid for digit recognition.
        """
        self.reset_state()
        self._validate_array("X", X)

        current = X
        layer_list: List[DenseLayer] = list(layers)
        if not layer_list:
            raise ValueError("layers must contain at least one DenseLayer")

        self.cache["X"] = X

        for idx, layer in enumerate(layer_list, start=1):
            layer_label = f"layer_{idx}"
            if layer.weights is None or layer.biases is None:
                current = layer.forward_pass(current)
                self.weighted_sums[layer_label] = current
                self.activations[layer_label] = current
                continue

            if idx == len(layer_list):
                # Output layer for classification: always softmax.
                activation_fn = Activations.softmax
            else:
                activation_fn = layer.activation_function
                if activation_fn not in (Activations.sigmoid, Activations.relu, None):
                    raise ValueError(
                        "Hidden layers must use sigmoid or ReLU activation in this educational setup"
                    )

            z_values, a_values = self.propagate_layer(
                current,
                layer.weights,
                layer.biases,
                activation_fn,
                layer_label,
            )
            layer.store_forward_values(current, z_values, a_values)

            self.cache[f"z_{layer_label}"] = z_values
            self.cache[f"a_{layer_label}"] = a_values
            current = a_values

        self.cache["a_output"] = current
        return current, self.cache

    # ------------------------------------------------------------------
    # Static compatibility wrappers used by current network.py
    # ------------------------------------------------------------------
    @staticmethod
    def forward_input_hidden(X, W_input_hidden, b_hidden, hidden_activation: str = "sigmoid"):
        """Compatibility helper: propagate only input -> hidden layer."""
        helper = ForwardPropagation()
        hidden_name = hidden_activation.lower()
        if hidden_name == "sigmoid":
            activation_fn = Activations.sigmoid
        elif hidden_name == "relu":
            activation_fn = Activations.relu
        else:
            raise ValueError("hidden_activation must be 'sigmoid' or 'relu'")

        z_hidden, a_hidden = helper.propagate_layer(
            X,
            W_input_hidden,
            b_hidden,
            activation_fn,
            layer_name="hidden",
        )
        return z_hidden, a_hidden

    @staticmethod
    def forward_hidden_output(a_hidden, W_hidden_output, b_output):
        """Compatibility helper: propagate only hidden -> output layer."""
        helper = ForwardPropagation()
        z_output, a_output = helper.propagate_layer(
            a_hidden,
            W_hidden_output,
            b_output,
            Activations.softmax,
            layer_name="output",
        )
        return z_output, a_output

    @staticmethod
    def full_forward_pass(X, W_input_hidden, b_hidden, W_hidden_output, b_output, hidden_activation: str = "sigmoid"):
        """Compatibility wrapper for the legacy full forward-pass signature."""
        return ForwardPropagation().full_forward_pass(
            X,
            W_input_hidden,
            b_hidden,
            W_hidden_output,
            b_output,
            hidden_activation=hidden_activation,
        )

    @staticmethod
    def forward_pass(X, W_input_hidden, b_hidden, W_hidden_output, b_output):
        """Current compatibility entry point used by network.py."""
        return ForwardPropagation.full_forward_pass(
            X,
            W_input_hidden,
            b_hidden,
            W_hidden_output,
            b_output,
            hidden_activation="sigmoid",
        )


if __name__ == "__main__":
    # Small smoke test for educational inspection.
    X = np.random.randn(784, 8)
    W1 = np.random.randn(64, 784) * 0.01
    b1 = np.zeros((64, 1))
    W2 = np.random.randn(10, 64) * 0.01
    b2 = np.zeros((10, 1))

    A_out, cache = ForwardPropagation.forward_pass(X, W1, b1, W2, b2)
    print("Output shape:", A_out.shape)
    print("Softmax first-column sum:", np.sum(A_out[:, 0]))
    print("Cache keys:", sorted(cache.keys()))
