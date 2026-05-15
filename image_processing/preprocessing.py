"""
Preprocessing pipeline for handwritten digit recognition.

This module orchestrates the full image-preparation flow before data is sent
into the neural network. A clean and consistent preprocessing stage is critical
because the network learns from numerical patterns, not raw pixels directly.

Pipeline order used here (required):
1) grayscale
2) resize (28x28)
3) normalization (0-255 -> 0-1)
4) flatten (28x28 -> 784 vector)

Why preprocessing is necessary:
- Raw images can have different sizes, channels, intensity scales, and background
  conventions. Neural networks need standardized inputs.
- Consistency reduces noise and helps the model focus on the relevant digit shape.

Why normalization improves training:
- Smaller, bounded values (0-1) make gradient updates more stable.
- It prevents very large activations and helps optimization converge faster.

How preprocessing affects prediction accuracy:
- If input format differs from what the model saw during training, predictions
  can degrade significantly.
- Correct preprocessing preserves shape information and aligns inference inputs
  with training distribution.
"""

import cv2
import numpy as np

try:
	from image_processing.grayscale import convert_to_grayscale, validate_grayscale_image
	from image_processing.resize import resize_to_mnist_format, validate_resize
	from image_processing.flatten import flatten_image, validate_flattened_shape
except ImportError:
	# Fallback for direct script execution from within image_processing/
	from grayscale import convert_to_grayscale, validate_grayscale_image  # type: ignore
	from resize import resize_to_mnist_format, validate_resize  # type: ignore
	from flatten import flatten_image, validate_flattened_shape  # type: ignore

try:
	from utils.math_utils import normalize_pixels
except ImportError:
	from math_utils import normalize_pixels  # type: ignore


def normalize_image(image: np.ndarray) -> np.ndarray:
	"""
	Normalize image pixel values from [0, 255] to [0, 1].

	Args:
		image: 2D image matrix (typically grayscale 28x28).

	Returns:
		np.ndarray: normalized image as float array.
	"""
	if not isinstance(image, np.ndarray):
		raise TypeError("image must be a NumPy array")
	return normalize_pixels(image)


def invert_image_if_needed(image: np.ndarray) -> np.ndarray:
	"""
	Optionally invert image for white-background inputs.

	Heuristic used:
	- If average intensity is high, the background is likely white.
	- Invert so digits become bright on dark background, which is common in
	  MNIST-like datasets.

	This step is optional and data-dependent. It improves consistency when
	camera or uploaded images use opposite contrast from training data.

	Args:
		image: grayscale image (usually uint8).

	Returns:
		np.ndarray: possibly inverted image.
	"""
	if not isinstance(image, np.ndarray):
		raise TypeError("image must be a NumPy array")

	# If image is already normalized, map to 0-255 for inversion then back.
	if image.dtype != np.uint8:
		scaled = np.clip(image * 255.0, 0, 255).astype(np.uint8)
		if float(np.mean(scaled)) > 127.0:
			inverted = cv2.bitwise_not(scaled)
			return (inverted.astype(np.float32) / 255.0).astype(image.dtype)
		return image

	if float(np.mean(image)) > 127.0:
		return cv2.bitwise_not(image)

	return image


def validate_preprocessed_output(vector: np.ndarray) -> bool:
	"""
	Ensure final preprocessed output has 784 values.

	Accepted shapes:
	- (784,)
	- (784, 1)
	- (1, 784)

	Args:
		vector: flattened output vector.

	Returns:
		bool: True if valid for the network input layer, else False.
	"""
	return validate_flattened_shape(vector)


def preprocess_image(image: np.ndarray) -> np.ndarray:
	"""
	Execute the full preprocessing pipeline for one image.

	Required order:
	1) grayscale
	2) resize to 28x28
	3) normalize to [0, 1]
	4) flatten to 784 vector

	Args:
		image: input image (RGB, grayscale, etc.) as NumPy array.

	Returns:
		np.ndarray: flattened normalized vector of shape (784,)

	Raises:
		ValueError: if any pipeline step produces invalid output.
		TypeError: if input is not an ndarray.
	"""
	if not isinstance(image, np.ndarray):
		raise TypeError("image must be a NumPy array")

	# 1) Grayscale
	gray = convert_to_grayscale(image)
	if not validate_grayscale_image(gray):
		raise ValueError("Grayscale conversion failed")

	# Optional inversion to align contrast conventions
	gray = invert_image_if_needed(gray)

	# 2) Resize to 28x28
	resized = resize_to_mnist_format(gray, width=28, height=28)
	if not validate_resize(resized):
		raise ValueError("Resize step failed to produce 28x28 image")

	# 3) Normalize to [0, 1]
	normalized = normalize_image(resized)

	# 4) Flatten to 784
	vector = flatten_image(normalized)
	vec_arr = np.asarray(vector)

	# Normalize shape to (784,) and validate
	if vec_arr.ndim == 2 and vec_arr.shape in ((784, 1), (1, 784)):
		vec_arr = vec_arr.reshape(784,)

	if vec_arr.shape != (784,):
		raise ValueError(f"Final preprocessed vector has invalid shape: {vec_arr.shape}")

	# Ensure dtype float and values in [0,1]
	vec_arr = vec_arr.astype(np.float32)
	if np.nanmin(vec_arr) < 0.0 - 1e-6 or np.nanmax(vec_arr) > 1.0 + 1e-6:
		# If values outside [0,1], attempt to clip and warn
		vec_arr = np.clip(vec_arr, 0.0, 1.0)

	return vec_arr


def display_preprocessing_steps() -> None:
	"""
	Print step-by-step preprocessing information.

	This helps students understand the transformation chain from raw image
	to neural-network-ready vector.
	"""
	print("=== Preprocessing Pipeline ===")
	print("1. Convert image to grayscale")
	print("   - Reduce channels from RGB(3) to grayscale(1)")
	print("2. Resize image to 28x28")
	print("   - Match MNIST and input layer size expectations")
	print("3. Normalize pixel values to [0, 1]")
	print("   - Improve training stability and convergence")
	print("4. Flatten matrix to 784-element vector")
	print("   - Required by fully connected layers")


if __name__ == "__main__":
	# Lightweight smoke example with synthetic RGB image.
	dummy = np.zeros((64, 64, 3), dtype=np.uint8)
	cv2.circle(dummy, (32, 32), 14, (255, 255, 255), thickness=-1)

	display_preprocessing_steps()
	out = preprocess_image(dummy)
	print("Output shape:", out.shape)
	print("Output min/max:", float(np.min(out)), float(np.max(out)))
