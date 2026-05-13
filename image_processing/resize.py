"""
Resize utilities for digit recognition preprocessing.

This module resizes input images to the 28x28 format used by MNIST-style
handwritten digit classifiers.

Integration targets:
- `image_processing/preprocessing.py`: call `resize_to_mnist_format` after
  grayscale conversion and before flattening.
- `image_processing/flatten.py`: receives the resized 28x28 image and converts
  it into a vector suitable for neural network input.

Educational context:
- Neural networks require fixed-size input tensors because weight matrices have
  fixed dimensions (for example, 784 = 28 * 28 input neurons).
- MNIST uses 28x28 as a compact representation of handwritten digits that keeps
  enough shape detail while remaining computationally efficient.
- Resizing can smooth or distort details depending on interpolation, so choosing
  an interpolation method matters for image quality and final model accuracy.
"""

import cv2
import numpy as np


def resize_to_mnist_format(image: np.ndarray, width: int = 28, height: int = 28) -> np.ndarray:
	"""
	Resize an image to MNIST-compatible dimensions (default 28x28).

	Why fixed input size is required:
	- A fully connected neural network expects a fixed-length vector.
	- For 28x28 images, flattening produces 784 values. This must match the
	  input layer size and associated weight matrix dimensions.

	Why MNIST uses 28x28:
	- It is a historical, well-studied benchmark size for handwritten digits.
	- 28x28 keeps digit structure while minimizing memory and compute cost.

	How resizing affects quality:
	- Downscaling can remove fine details/noise.
	- Upscaling can blur edges or create interpolation artifacts.
	- `INTER_AREA` is commonly robust for shrinking images.

	Args:
		image: input NumPy image (grayscale or color).
		width: target width (default 28).
		height: target height (default 28).

	Returns:
		np.ndarray: resized image with shape (height, width) for grayscale,
		or (height, width, channels) for color images.

	Raises:
		TypeError: if input is not a NumPy array.
		ValueError: if image is empty or target size invalid.
	"""
	if not isinstance(image, np.ndarray):
		raise TypeError("image must be a NumPy array")

	if image.size == 0:
		raise ValueError("image is empty")

	if width <= 0 or height <= 0:
		raise ValueError("width and height must be positive integers")

	resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
	return resized


def validate_resize(image: np.ndarray) -> bool:
	"""
	Validate that the image dimensions are exactly 28x28.

	Accepts:
	- grayscale shape: (28, 28)
	- single-channel explicit shape: (28, 28, 1)
	- color shape: (28, 28, 3)

	Args:
		image: resized image to validate.

	Returns:
		bool: True if dimensions match 28x28 spatially, False otherwise.
	"""
	if not isinstance(image, np.ndarray):
		return False

	if image.ndim == 2:
		return image.shape == (28, 28)

	if image.ndim == 3:
		return image.shape[0] == 28 and image.shape[1] == 28 and image.shape[2] in (1, 3)

	return False


def display_resize_info(original_image: np.ndarray, resized_image: np.ndarray) -> None:
	"""
	Print informative statistics before and after resizing.

	This is useful in educational debugging to inspect whether preprocessing
	preserves meaningful intensity ranges and expected geometry.

	Args:
		original_image: image before resize.
		resized_image: image after resize.
	"""
	if not isinstance(original_image, np.ndarray) or not isinstance(resized_image, np.ndarray):
		raise TypeError("Both original_image and resized_image must be NumPy arrays")

	print("=== Resize Info ===")
	print(f"Original shape: {original_image.shape}")
	print(f"Resized shape:  {resized_image.shape}")
	print(f"Valid 28x28:    {validate_resize(resized_image)}")
	print("--- Original stats ---")
	print(f"dtype: {original_image.dtype}")
	print(f"min:   {float(np.min(original_image)):.4f}")
	print(f"max:   {float(np.max(original_image)):.4f}")
	print(f"mean:  {float(np.mean(original_image)):.4f}")
	print("--- Resized stats ---")
	print(f"dtype: {resized_image.dtype}")
	print(f"min:   {float(np.min(resized_image)):.4f}")
	print(f"max:   {float(np.max(resized_image)):.4f}")
	print(f"mean:  {float(np.mean(resized_image)):.4f}")


if __name__ == "__main__":
	# Small local smoke check with synthetic grayscale image.
	sample = np.random.randint(0, 256, size=(64, 64), dtype=np.uint8)
	resized = resize_to_mnist_format(sample)
	display_resize_info(sample, resized)
