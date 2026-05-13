"""
Dense neural network layers for the educational handwritten digit project.

This module handles only layer-local responsibilities:
- weights and biases
- neuron activations
- forward-pass cache values
- layer-specific parameter initialization

Why dense layers matter:
- A dense layer connects every neuron from the previous layer to every neuron
  in the current layer.
- The weights form a matrix that controls how strongly each input affects each
  neuron.
- Biases let neurons shift their activation threshold.
- Correct dimensions are essential because every matrix multiplication must be
  mathematically valid.
"""

from __future__ import annotations

from typing import Callable, Optional, Dict, Any

import numpy as np

try:
    from activations import Activations
except ImportError:
    from neural_network.activations import Activations  # type: ignore

try:
    from weights_initializer import (
        initialize_weights_random,
        initialize_weights_xavier,
        initialize_weights_small_value,
        initialize_bias_hidden,
        initialize_bias_output,
    )
except ImportError:
    from neural_network.weights_initializer import (  # type: ignore
        initialize_weights_random,
        initialize_weights_xavier,
        initialize_weights_small_value,
        initialize_bias_hidden,
        initialize_bias_output,
    )

try:
    from utils.matrix_utils import (
        check_for_nan,
        get_matrix_shape,
        validate_matrix_multiplication,
    )
except ImportError:
    from matrix_utils import (  # type: ignore
        check_for_nan,
        get_matrix_shape,
        validate_matrix_multiplication,
    )


def _resolve_activation(activation_function: Optional[Callable], activation_name: Optional[str]):
    """Resolve an activation function from either a callable or a name."""
    if activation_function is not None:
        return activation_function

    if activation_name is None:
        return None

    name = activation_name.lower()
    if name == "sigmoid":
        return Activations.sigmoid
    if name == "relu":
        return Activations.relu
    if name == "softmax":
        return Activations.softmax
    if name in {"linear", "none"}:
        return None

    raise ValueError(f"Unsupported activation name: {activation_name}")


def _resolve_init_method(initialization_method: str):
    """Return a weight initializer matching the requested strategy."""
    method = (initialization_method or "he").lower()
    if method == "he":
        return "he"
    if method == "xavier":
        return "xavier"
    if method == "random":
        return "random"
    if method in {"small", "small_value", "small-value"}:
        return "small"
    if method in {"none", "zeros"}:
        return "none"

    raise ValueError(f"Unsupported initialization method: {initialization_method}")


class DenseLayer:
    """Reusable dense layer that stores parameters and forward-pass caches."""

    def __init__(
        self,
        number_of_neurons: int,
        prev_layer_size: int,
        layer_name: str = "",
        activation_function: Optional[Callable] = None,
        activation_name: Optional[str] = None,
        initialization_method: str = "he",
    ) -> None:
        self.number_of_neurons = int(number_of_neurons)
        self.prev_layer_size = int(prev_layer_size)
        self.layer_name = layer_name or "dense"

        # Dense layers connect every neuron in the previous layer to every
        # neuron in the current layer through the weight matrix.
        self.activation_function = _resolve_activation(activation_function, activation_name)
        self.initialization_method = _resolve_init_method(initialization_method)

        self.weights: Optional[np.ndarray] = None
        self.biases: Optional[np.ndarray] = None

        # Compatibility alias used by older code and tests.
        self.bias: Optional[np.ndarray] = None

        self.z_values: Optional[np.ndarray] = None
        self.activations: Optional[np.ndarray] = None
        self.delta: Optional[np.ndarray] = None
        self.A_prev: Optional[np.ndarray] = None

        self.forward_passes = 0
        self.backward_passes = 0

        self.initialize_parameters()

    def initialize_parameters(self) -> None:
        """
        Initialize weights and biases for the layer.

        Initialization is layer-specific because the best strategy depends on
        the activation function and the number of inputs.
        """
        method = self.initialization_method
        if method == "he":
            self.weights = initialize_weights_random(
                self.prev_layer_size,
                self.number_of_neurons,
                scale=np.sqrt(2.0 / self.prev_layer_size),
            )
        elif method == "xavier":
            self.weights = initialize_weights_xavier(
                self.prev_layer_size,
                self.number_of_neurons,
            )
        elif method == "random":
            self.weights = initialize_weights_random(
                self.prev_layer_size,
                self.number_of_neurons,
            )
        elif method == "small":
            self.weights = initialize_weights_small_value(
                self.prev_layer_size,
                self.number_of_neurons,
            )
        elif method == "none":
            self.weights = None
        else:
            raise ValueError(f"Unsupported initialization method: {method}")

        # Biases are commonly initialized to zero because they do not need the
        # same symmetry-breaking treatment as weights.
        if self.weights is None:
            self.biases = None
        elif self.activation_function is Activations.softmax:
            self.biases = initialize_bias_output(self.number_of_neurons)
        else:
            self.biases = initialize_bias_hidden(self.number_of_neurons)

        self.bias = self.biases

    def store_forward_values(self, A_prev: np.ndarray, Z: np.ndarray, A: np.ndarray) -> None:
        """Store the values needed later by backpropagation and debugging."""
        self.A_prev = np.asarray(A_prev).copy()
        self.z_values = np.asarray(Z).copy()
        self.activations = np.asarray(A).copy()

    def reset_gradients(self) -> None:
        """Clear cached delta values without changing weights or biases."""
        self.delta = None

    def forward_pass(self, A_prev: np.ndarray) -> np.ndarray:
        """
        Compute the dense-layer forward pass.

        Mathematical form:
            Z = W @ A_prev + b
            A = activation(Z)
        """
        if self.weights is None or self.biases is None:
            # Input-like layers may intentionally not have parameters.
            self.store_forward_values(A_prev, A_prev, A_prev)
            self.forward_passes += 1
            return A_prev.copy()

        A_prev = np.asarray(A_prev)

        if not validate_matrix_multiplication(self.weights, A_prev):
            raise ValueError(
                f"Cannot multiply weights {get_matrix_shape(self.weights)} with A_prev {get_matrix_shape(A_prev)}"
            )

        Z = np.dot(self.weights, A_prev) + self.biases
        if self.activation_function is None:
            A = Z
        else:
            A = self.activation_function(Z)

        self.store_forward_values(A_prev, Z, A)
        self.forward_passes += 1
        return A

    def save_activations(self, A: np.ndarray) -> None:
        """Compatibility helper to store activations manually."""
        if A.shape[0] != self.number_of_neurons:
            raise ValueError(
                f"Dimensión de activaciones {A.shape[0]} no coincide con number_of_neurons {self.number_of_neurons}"
            )
        self.activations = A.copy()

    def save_delta(self, delta_values: np.ndarray) -> None:
        """Store backpropagation delta values for this layer."""
        if delta_values.shape[0] != self.number_of_neurons:
            raise ValueError(
                f"Dimensión de delta {delta_values.shape[0]} no coincide con number_of_neurons {self.number_of_neurons}"
            )
        self.delta = delta_values.copy()
        self.backward_passes += 1

    def reset_temporary_values(self) -> None:
        """Clear cache values used during a training step."""
        self.z_values = None
        self.activations = None
        self.delta = None
        self.A_prev = None

    def reset_counters(self) -> None:
        """Reset forward/backward counters used for debugging."""
        self.forward_passes = 0
        self.backward_passes = 0

    def get_weight_statistics(self) -> Dict[str, Any]:
        """Return weight statistics for debugging."""
        if self.weights is None:
            return {
                'layer_name': self.layer_name,
                'mean': None,
                'std': None,
                'min': None,
                'max': None,
                'shape': None,
                'has_nan': False,
                'has_inf': False,
            }

        return {
            'layer_name': self.layer_name,
            'mean': float(np.mean(self.weights)),
            'std': float(np.std(self.weights)),
            'min': float(np.min(self.weights)),
            'max': float(np.max(self.weights)),
            'shape': self.weights.shape,
            'has_nan': bool(np.any(np.isnan(self.weights))),
            'has_inf': bool(np.any(np.isinf(self.weights))),
        }

    def get_layer_info(self) -> Dict[str, Any]:
        """Return a summary of the layer configuration and stored values."""
        return {
            'layer_name': self.layer_name,
            'number_of_neurons': self.number_of_neurons,
            'prev_layer_size': self.prev_layer_size,
            'weights_shape': self.weights.shape if self.weights is not None else None,
            'bias_shape': self.biases.shape if self.biases is not None else None,
            'activation_function': self.activation_function.__name__ if self.activation_function else "None",
            'initialization_method': self.initialization_method,
            'forward_passes': self.forward_passes,
            'backward_passes': self.backward_passes,
            'z_values_shape': self.z_values.shape if self.z_values is not None else None,
            'activations_shape': self.activations.shape if self.activations is not None else None,
            'delta_shape': self.delta.shape if self.delta is not None else None,
        }

    # Compatibility alias for older code that expects a singular bias field.
    @property
    def bias(self) -> Optional[np.ndarray]:
        return self.biases

    @bias.setter
    def bias(self, value: Optional[np.ndarray]) -> None:
        self.biases = value


class HiddenLayer(DenseLayer):
    """Compatibility wrapper for a hidden dense layer using ReLU by default."""

    def __init__(self, number_of_neurons, prev_layer_size, layer_name="hidden"):
        super().__init__(
            number_of_neurons=number_of_neurons,
            prev_layer_size=prev_layer_size,
            layer_name=layer_name if layer_name else f"hidden_{number_of_neurons}",
            activation_function=Activations.relu,
            initialization_method="he",
        )


class OutputLayer(DenseLayer):
    """Compatibility wrapper for an output dense layer using Softmax."""

    def __init__(self, number_of_neurons, prev_layer_size, layer_name="output"):
        super().__init__(
            number_of_neurons=number_of_neurons,
            prev_layer_size=prev_layer_size,
            layer_name=layer_name if layer_name else f"output_{number_of_neurons}",
            activation_function=Activations.softmax,
            initialization_method="xavier",
        )


class InputLayer(DenseLayer):
    """Compatibility wrapper for an input layer that only stores the input."""

    def __init__(self, input_size, layer_name="input"):
        super().__init__(
            number_of_neurons=input_size,
            prev_layer_size=input_size,
            layer_name=layer_name if layer_name else "input",
            activation_function=None,
            initialization_method="none",
        )

    def forward_pass(self, X: np.ndarray) -> np.ndarray:
        self.store_forward_values(X, X, X)
        self.forward_passes += 1
        return X.copy()


# Compatibility alias used by tests and older modules.
Layer = DenseLayer
DenseLayerAlias = DenseLayer


if __name__ == "__main__":
    # Minimal smoke test.
    hidden = HiddenLayer(64, 784, "hidden")
    output = OutputLayer(10, 64, "output")
    X = np.random.randn(784, 5)
    A_hidden = hidden.forward_pass(X)
    A_output = output.forward_pass(A_hidden)

    print("Hidden layer info:", hidden.get_layer_info())
    print("Output layer info:", output.get_layer_info())
    print("Output shape:", A_output.shape)
