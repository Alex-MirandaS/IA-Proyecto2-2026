"""
Flattening utilities for digit-recognition preprocessing.

This module converts image matrices (typically 28x28) into vectors compatible
with a fully connected neural network input layer.

Integration targets:
- `image_processing/preprocessing.py`: call `flatten_image` after grayscale+resize
- `neural_network/network.py`: receives flattened vectors as model inputs

Educational overview:
- Matrices (2D) represent spatial layouts (rows x columns of pixels).
- Vectors (1D) are linear lists of values.
- Fully connected layers expect vectors because each input neuron receives
  one scalar feature value; for 28x28, this becomes 784 inputs.
"""

import numpy as np


def flatten_image(image: np.ndarray) -> np.ndarray:
	"""
	Convert a 28x28 image matrix into a 784-element vector.

	Why flattening is necessary for fully connected layers:
	- A dense layer computes matrix multiplication W @ x + b.
	- `x` must be a vector of features, not a 2D image grid.
	- For MNIST-style input: 28 * 28 = 784 features.

	Args:
		image: NumPy image array, expected shape (28, 28)

	Returns:
		np.ndarray: flattened vector shape (784,)

	Raises:
		TypeError: if input is not a NumPy array
		ValueError: if shape is not exactly 28x28
	"""
	if not isinstance(image, np.ndarray):
		raise TypeError("image must be a NumPy array")

	if image.shape != (28, 28):
		raise ValueError(f"Expected image shape (28, 28), got {image.shape}")

	return image.reshape(-1)


def reshape_to_column_vector(vector: np.ndarray) -> np.ndarray:
	"""
	Convert a vector into column format.

	Column vectors are often used in educational neural-network implementations
	because equations are written with shape (n_features, 1) for one sample.

	Args:
		vector: 1D or 2D vector-like array

	Returns:
		np.ndarray: column vector with shape (n, 1)

	Raises:
		TypeError: if input is not a NumPy array
		ValueError: if input shape is not vector-like
	"""
	if not isinstance(vector, np.ndarray):
		raise TypeError("vector must be a NumPy array")

	if vector.ndim == 1:
		return vector.reshape(-1, 1)

	if vector.ndim == 2:
		# Already column vector
		if vector.shape[1] == 1:
			return vector
		# Row vector -> transpose
		if vector.shape[0] == 1:
			return vector.T

	raise ValueError(f"Expected vector-like shape, got {vector.shape}")


def validate_flattened_shape(vector: np.ndarray) -> bool:
	"""
	Validate that a flattened digit vector contains exactly 784 values.

	Accepts common formats:
	- (784,)     -> flat vector
	- (784, 1)   -> column vector
	- (1, 784)   -> row vector

	Args:
		vector: NumPy array to validate

	Returns:
		bool: True if vector contains 784 elements in a valid vector shape
	"""
	if not isinstance(vector, np.ndarray):
		return False

	if vector.ndim == 1:
		return vector.shape[0] == 784

	if vector.ndim == 2:
		if vector.shape == (784, 1) or vector.shape == (1, 784):
			return True
		# Generic vector-like 2D with 784 elements total
		if 1 in vector.shape and vector.size == 784:
			return True

	return False


if __name__ == "__main__":
	# Quick smoke example
	sample = np.arange(28 * 28, dtype=np.float32).reshape(28, 28)
	flat = flatten_image(sample)
	col = reshape_to_column_vector(flat)

	print("flat shape:", flat.shape)
	print("column shape:", col.shape)
	print("valid flat:", validate_flattened_shape(flat))
	print("valid col:", validate_flattened_shape(col))
