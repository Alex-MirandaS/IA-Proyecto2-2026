"""
Weight and bias initialization utilities for the educational neural network.

This module handles only parameter initialization:
- weight initialization
- bias initialization

Supported initialization strategies for weights:
- random initialization
- Xavier/Glorot initialization
- small-value initialization

Why initialization matters:
- If all weights start at zero, neurons learn the same features
  (symmetry problem) and the network fails to diversify.
- If weights are too large, activations can saturate and gradients can explode.
- If weights are too small, gradients can vanish and learning becomes slow.
- Xavier initialization helps keep variance stable through layers, especially
  for sigmoid/tanh-style activations.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def _rng_with_seed(seed: Optional[int]) -> np.random.Generator:
    """Create a NumPy random generator with an optional seed."""
    return np.random.default_rng(seed)


def initialize_weights_random(
    input_dim: int,
    output_dim: int,
    seed: Optional[int] = None,
    scale: float = 0.01,
) -> np.ndarray:
    """
    Random weight initialization using a small normal distribution.

    Educational note:
    - Randomness breaks symmetry between neurons.
    - A small scale helps prevent exploding activations at the start.
    """
    rng = _rng_with_seed(seed)
    return rng.normal(loc=0.0, scale=scale, size=(output_dim, input_dim))


def initialize_weights_xavier(
    input_dim: int,
    output_dim: int,
    seed: Optional[int] = None,
    uniform: bool = True,
) -> np.ndarray:
    """
    Xavier/Glorot initialization.

    Why Xavier helps:
    - It keeps the variance of activations and gradients more stable.
    - This reduces the risk of vanishing gradients in sigmoid/tanh networks
      and helps avoid exploding values.

    By default, this uses the common uniform Xavier form:
        W ~ U[-limit, limit], limit = sqrt(6 / (fan_in + fan_out))
    """
    rng = _rng_with_seed(seed)
    fan_in = input_dim
    fan_out = output_dim

    if uniform:
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        return rng.uniform(-limit, limit, size=(output_dim, input_dim))

    std = np.sqrt(2.0 / (fan_in + fan_out))
    return rng.normal(0.0, std, size=(output_dim, input_dim))


def initialize_weights_small_value(
    input_dim: int,
    output_dim: int,
    seed: Optional[int] = None,
    low: float = -0.001,
    high: float = 0.001,
) -> np.ndarray:
    """
    Small-value weight initialization.

    Educational note:
    - Very small values reduce the chance of large initial activations.
    - Useful for simple educational setups where predictable scaling is desired.
    """
    rng = _rng_with_seed(seed)
    return rng.uniform(low, high, size=(output_dim, input_dim))


def initialize_bias_hidden(hidden_dim: int, seed: Optional[int] = None, method: str = "zeros") -> np.ndarray:
    """
    Initialize the bias vector for a hidden layer.

    Biases are commonly initialized to zero because they do not suffer from
    the same symmetry issue as weights, but we still offer small/random
    options for educational experimentation.

    Args:
        hidden_dim: number of neurons in the hidden layer.
        seed: optional seed.
        method: "zeros", "random", or "small".
    """
    if method == "zeros":
        return np.zeros((hidden_dim, 1), dtype=float)

    rng = _rng_with_seed(seed)
    if method == "random":
        return rng.normal(0.0, 0.01, size=(hidden_dim, 1))
    if method == "small":
        return rng.uniform(-0.001, 0.001, size=(hidden_dim, 1))

    raise ValueError(f"Unsupported bias initialization method: {method}")


def initialize_bias_output(output_dim: int, seed: Optional[int] = None, method: str = "zeros") -> np.ndarray:
    """
    Initialize the bias vector for the output layer.

    Biases are usually zero-initialized, but small values are available for
    experimentation and consistent educational demonstrations.
    """
    if method == "zeros":
        return np.zeros((output_dim, 1), dtype=float)

    rng = _rng_with_seed(seed)
    if method == "random":
        return rng.normal(0.0, 0.01, size=(output_dim, 1))
    if method == "small":
        return rng.uniform(-0.001, 0.001, size=(output_dim, 1))

    raise ValueError(f"Unsupported bias initialization method: {method}")


# ----------------------------------------------------------------------
# Compatibility aliases for existing code paths and older educational APIs
# ----------------------------------------------------------------------
def initialize_weights_input_hidden(input_dim: int = 784, hidden_dim: int = 64, seed: Optional[int] = None) -> np.ndarray:
    """Compatibility alias using small-value initialization by default."""
    return initialize_weights_small_value(input_dim, hidden_dim, seed=seed)


def initialize_weights_hidden_output(hidden_dim: int = 64, output_dim: int = 10, seed: Optional[int] = None) -> np.ndarray:
    """Compatibility alias using small-value initialization by default."""
    return initialize_weights_small_value(hidden_dim, output_dim, seed=seed)


def initialize_bias_hidden_small(hidden_dim: int = 64, seed: Optional[int] = None) -> np.ndarray:
    """Compatibility helper for small-value bias initialization."""
    return initialize_bias_hidden(hidden_dim, seed=seed, method="small")


def initialize_bias_output_small(output_dim: int = 10, seed: Optional[int] = None) -> np.ndarray:
    """Compatibility helper for small-value bias initialization."""
    return initialize_bias_output(output_dim, seed=seed, method="small")


if __name__ == "__main__":
    # Demonstration of the available initialization strategies.
    W_random = initialize_weights_random(784, 64, seed=42)
    W_xavier = initialize_weights_xavier(784, 64, seed=42)
    W_small = initialize_weights_small_value(784, 64, seed=42)
    b_h = initialize_bias_hidden(64)
    b_o = initialize_bias_output(10)

    print("Random weights:", W_random.shape, f"mean={W_random.mean():.6f}", f"std={W_random.std():.6f}")
    print("Xavier weights:", W_xavier.shape, f"mean={W_xavier.mean():.6f}", f"std={W_xavier.std():.6f}")
    print("Small-value weights:", W_small.shape, f"mean={W_small.mean():.6f}", f"std={W_small.std():.6f}")
    print("Hidden bias shape:", b_h.shape)
    print("Output bias shape:", b_o.shape)
