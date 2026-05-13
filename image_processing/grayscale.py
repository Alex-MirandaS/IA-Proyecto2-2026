"""
Grayscale utilities for handwritten digit recognition.

This module converts RGB images to grayscale and validates that images are
compatible with a digit-classification preprocessing pipeline.

Integration targets:
- preprocessing.py: call `convert_to_grayscale` before resize/flatten
- camera_handler.py: validate camera frames and inspect grayscale stats

Educational context:
- Digit recognition usually focuses on shape/contrast rather than color.
- RGB images have 3 channels (Red, Green, Blue); grayscale has 1 channel.
- Using grayscale reduces input size by ~3x, which lowers memory usage and
  computational cost during forward/backward passes.
"""

import cv2
import numpy as np


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
	"""
	Convert an RGB image to grayscale.

	Why grayscale is used in digit recognition:
	- Digits are defined mainly by edges and intensity patterns, not color.
	- A single luminance channel usually preserves the useful information.
	- Fewer input values means fewer operations and faster training/inference.

	Args:
		image: input image as NumPy array.
			   Expected RGB shape: (height, width, 3)
			   Also accepts already-grayscale arrays and returns them unchanged.

	Returns:
		np.ndarray: grayscale image with shape (height, width).

	Raises:
		ValueError: if the input does not have a valid image shape.
		TypeError: if input is not a NumPy array.
	"""
	if not isinstance(image, np.ndarray):
		raise TypeError("image must be a NumPy array")

	if image.ndim == 2:
		# Already grayscale
		return image

	if image.ndim == 3 and image.shape[2] == 1:
		# Single-channel image stored with explicit channel dimension
		return image[:, :, 0]

	if image.ndim == 3 and image.shape[2] == 3:
		# Requirement specifies RGB input.
		return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

	raise ValueError(
		"Invalid image shape. Expected (H, W), (H, W, 1), or RGB (H, W, 3)."
	)


def validate_grayscale_image(image: np.ndarray) -> bool:
	"""
	Verify that an image contains only one channel (grayscale format).

	A valid grayscale image can be:
	- 2D array: (height, width)
	- 3D single-channel array: (height, width, 1)

	Args:
		image: NumPy array image.

	Returns:
		bool: True if image is grayscale-compatible, False otherwise.
	"""
	if not isinstance(image, np.ndarray):
		return False

	if image.ndim == 2:
		return True

	if image.ndim == 3 and image.shape[2] == 1:
		return True

	return False


def display_grayscale_info(image: np.ndarray) -> None:
	"""
	Print grayscale image dimensions and pixel statistics.

	Useful for educational debugging in preprocessing/camera stages,
	so students can inspect data range and confirm expected shape.

	Printed stats:
	- shape
	- dtype
	- min pixel value
	- max pixel value
	- mean pixel value
	- std pixel value

	Args:
		image: grayscale image as NumPy array.

	Raises:
		ValueError: if the image is not grayscale.
	"""
	if not validate_grayscale_image(image):
		raise ValueError("Image is not grayscale. Convert it first with convert_to_grayscale().")

	# Normalize shape to 2D for reporting consistency
	gray = image if image.ndim == 2 else image[:, :, 0]

	print("=== Grayscale Image Info ===")
	print(f"Shape: {gray.shape}")
	print(f"Dtype: {gray.dtype}")
	print(f"Min pixel: {float(np.min(gray)):.4f}")
	print(f"Max pixel: {float(np.max(gray)):.4f}")
	print(f"Mean pixel: {float(np.mean(gray)):.4f}")
	print(f"Std pixel: {float(np.std(gray)):.4f}")


if __name__ == "__main__":
	# Tiny local smoke test with a synthetic RGB image.
	rgb = np.zeros((4, 4, 3), dtype=np.uint8)
	rgb[1:3, 1:3, :] = [255, 120, 10]

	gray = convert_to_grayscale(rgb)
	print("Is grayscale valid?", validate_grayscale_image(gray))
	display_grayscale_info(gray)
