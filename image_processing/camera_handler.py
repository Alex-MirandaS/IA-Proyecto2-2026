"""
Camera handler for real-time handwritten digit recognition.

This module manages webcam access and image capture so frames can be passed
through the preprocessing pipeline and then into the neural network for
prediction.

Educational context:
- Webcam frames are captured as arrays of pixels.
- Those frames must be preprocessed before prediction so they match the
  network's expected 28x28 grayscale input format.
- Without preprocessing, prediction quality usually drops because the model
  sees a different data distribution than during training.

Integration targets:
- `image_processing/preprocessing.py`
- `neural_network/network.py`
"""

from typing import Optional

import cv2
import numpy as np

try:
	from image_processing.preprocessing import preprocess_image
except ImportError:
	# Allows running from inside image_processing/ during development.
	from preprocessing import preprocess_image  # type: ignore


class CameraHandler:
	"""
	Manage webcam stream, frame capture, snapshots, and cleanup.

	How webcam frames are captured:
	- OpenCV opens the camera device and returns each frame as a NumPy array.
	- Each frame is typically RGB/BGR image data that must be converted and
	  standardized before entering the neural network.

	Why preprocessing is required before prediction:
	- The network expects a fixed-size numerical vector (784 inputs).
	- Raw webcam frames are usually larger, colored, and have different contrast.
	- Preprocessing transforms them into the same representation used in training.
	"""

	def __init__(self, camera_index: int = 0) -> None:
		self.camera_index = camera_index
		self.camera: Optional[cv2.VideoCapture] = None
		self.last_frame: Optional[np.ndarray] = None
		self.is_running: bool = False

	def start_camera(self) -> None:
		"""
		Open the webcam stream.

		Raises:
			RuntimeError: if the camera cannot be opened.
		"""
		if self.camera is not None and self.camera.isOpened():
			self.is_running = True
			return

		self.camera = cv2.VideoCapture(self.camera_index)
		if not self.camera.isOpened():
			self.camera = None
			self.is_running = False
			raise RuntimeError(f"Camera unavailable at index {self.camera_index}")

		self.is_running = True

	def capture_frame(self) -> np.ndarray:
		"""
		Capture the current frame from the webcam.

		Returns:
			np.ndarray: captured frame in BGR format (OpenCV default).

		Raises:
			RuntimeError: if the camera is not started or frame capture fails.
		"""
		if self.camera is None or not self.camera.isOpened():
			raise RuntimeError("Camera is not started. Call start_camera() first.")

		ok, frame = self.camera.read()
		if not ok or frame is None:
			raise RuntimeError("Failed to capture frame from webcam")

		self.last_frame = frame
		return frame

	def display_camera_feed(self, window_name: str = "Webcam Feed") -> None:
		"""
		Show the real-time webcam feed.

		Press 'q' to quit.

		Educational note:
		- Real-time display helps students see how the camera input changes
		  before preprocessing and prediction.

		Raises:
			RuntimeError: if the camera cannot be started or a frame is invalid.
		"""
		self.start_camera()

		try:
			while True:
				frame = self.capture_frame()
				if frame is None or frame.size == 0:
					raise RuntimeError("Invalid camera frame received")

				cv2.imshow(window_name, frame)
				key = cv2.waitKey(1) & 0xFF
				if key == ord('q'):
					break
		finally:
			self.stop_camera()
			cv2.destroyAllWindows()

	def save_snapshot(self, filepath: str) -> None:
		"""
		Save the last captured image to disk.

		Args:
			filepath: output path for the snapshot.

		Raises:
			RuntimeError: if no frame has been captured yet or save fails.
		"""
		if self.last_frame is None:
			raise RuntimeError("No captured frame available. Call capture_frame() first.")

		success = cv2.imwrite(filepath, self.last_frame)
		if not success:
			raise RuntimeError(f"Failed to save snapshot to {filepath}")

	def stop_camera(self) -> None:
		"""
		Release webcam safely.

		This is important to free the camera device for other applications
		and to avoid resource leaks.
		"""
		if self.camera is not None:
			if self.camera.isOpened():
				self.camera.release()
		self.camera = None
		self.is_running = False

	def preprocess_last_frame(self) -> np.ndarray:
		"""
		Convert the most recent frame into a neural-network-ready vector.

		Returns:
			np.ndarray: preprocessed 784-element vector.

		Raises:
			RuntimeError: if no frame exists.
		"""
		if self.last_frame is None:
			raise RuntimeError("No captured frame available. Call capture_frame() first.")

		# OpenCV captures BGR frames by default; preprocessing expects image arrays.
		# The preprocessing pipeline will grayscale, resize, normalize, and flatten.
		return preprocess_image(self.last_frame)

	def predict_last_frame(self, network) -> int:
		"""
		Preprocess the latest frame and run prediction with a trained network.

		Args:
			network: trained `NeuralNetwork` instance.

		Returns:
			int: predicted digit class.

		Raises:
			RuntimeError: if no frame exists or network prediction fails.
		"""
		vector = self.preprocess_last_frame()
		# Network expects shape (784, 1) for one sample.
		X = vector.reshape(-1, 1)
		prediction = network.predict(X)
		# predict() returns array-like class predictions
		return int(prediction[0]) if hasattr(prediction, '__len__') else int(prediction)


if __name__ == "__main__":
	# Minimal manual test (requires a working webcam and OpenCV installed).
	handler = CameraHandler()
	try:
		handler.start_camera()
		frame = handler.capture_frame()
		print("Captured frame shape:", frame.shape)
		handler.save_snapshot("camera_snapshot.jpg")
		print("Snapshot saved to camera_snapshot.jpg")
	finally:
		handler.stop_camera()

