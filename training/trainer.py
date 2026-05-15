"""
Trainer module for the educational neural network project.

This file orchestrates end-to-end training with:
- mini-batch management
- forward propagation
- loss and accuracy computation
- backpropagation
- weight updates
- history tracking
- logging and debug export

Educational overview:
- Epoch: one full pass over the training dataset.
- Iteration: one parameter update (typically one mini-batch step).
- Batch / Mini-batch: subset of data used to estimate gradient.
- Forward propagation: compute predictions from input to output.
- Backpropagation: compute gradients of loss w.r.t. parameters.
- Gradient descent: update parameters opposite to gradient direction.

Why loss should decrease:
In a stable setup (reasonable learning rate, correct implementation,
well-conditioned data), gradient descent should reduce average training
loss over epochs. Small fluctuations are normal due to mini-batch noise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np

try:
	from training.batch_manager import BatchManager
	from training.training_history import TrainingHistory
	from neural_network.loss_functions import cross_entropy_loss
except ImportError:
	from batch_manager import BatchManager
	from training_history import TrainingHistory
	from loss_functions import cross_entropy_loss  # type: ignore

try:
	from utils.file_utils import (
		append_log,
		export_debug_step,
		save_matrix_to_txt,
		save_report,
		ensure_directory_exists,
	)
except ImportError:
	from file_utils import (  # type: ignore
		append_log,
		export_debug_step,
		save_matrix_to_txt,
		save_report,
		ensure_directory_exists,
	)

# Core NN modules (explicit imports for integration visibility)
try:
	from neural_network.metrics import Metrics
	from neural_network.activations import Activations
	from neural_network.forward import ForwardPropagation
	from neural_network.backpropagation import Backpropagation
	from neural_network.optimizer import Optimizer
	from neural_network.debug_logger import DebugLogger
except ImportError:
	from metrics import Metrics  # type: ignore
	from activations import Activations  # type: ignore
	from forward import ForwardPropagation  # type: ignore
	from backpropagation import Backpropagation  # type: ignore
	from optimizer import Optimizer  # type: ignore
	from debug_logger import DebugLogger  # type: ignore


class Trainer:
	"""
	High-level orchestrator for neural network training.

	Args:
		network: instance compatible with methods
				 `forward_pass`, `backward_pass`, `update_weights`
		dataset: training data container. Accepted formats:
				 - dict: {'X_train','Y_train', optional 'X_val','Y_val'}
				 - tuple/list: (X_train, Y_train) or (X_train, Y_train, X_val, Y_val)
		learning_rate: learning rate to apply to network
		epochs: number of epochs to train
		batch_size: mini-batch size
		debug: if True, export additional debug snapshots
		log_dir: directory for logs/history/report
		export_dir: directory for weights/debug exports
	"""

	def __init__(
		self,
		network,
		dataset,
		learning_rate: float,
		epochs: int,
		batch_size: int,
		debug: bool = False,
		log_dir: str = "logs",
		export_dir: str = "exports",
	) -> None:
		self.network = network
		# Accept dataset passed explicitly or loaded from Flask app context
		self.dataset = dataset
		if self.dataset is None:
			try:
				from flask import current_app
				ds = current_app.extensions.get("training_dataset")
				if ds is None:
					raise ValueError("No dataset provided and no 'training_dataset' found in current_app.extensions")
				self.dataset = ds
			except Exception:
				# No Flask context available or dataset missing
				raise ValueError("Dataset not provided and no Flask app context with 'training_dataset' available")
		self.learning_rate = float(learning_rate)
		self.epochs = int(epochs)
		self.batch_size = int(batch_size)
		self.debug = bool(debug)

		self.log_dir = Path(log_dir)
		self.export_dir = Path(export_dir)
		ensure_directory_exists(str(self.log_dir))
		ensure_directory_exists(str(self.export_dir))

		# Set network LR explicitly so trainer controls step size.
		if hasattr(self.network, "learning_rate"):
			self.network.learning_rate = self.learning_rate

		self.history = TrainingHistory()
		self.logger = DebugLogger(verbose=self.debug)
		self.global_iteration = 0

		# Auto-save checkpoints at key epochs requested by the user.
		self.auto_save_epochs = {1, 50, 100}

		# Expose module integrations explicitly (for educational tracing).
		self.forward_module = ForwardPropagation
		self.backprop_module = Backpropagation
		self.optimizer_module = Optimizer
		self.metrics_module = Metrics

		self.X_train, self.Y_train, self.X_val, self.Y_val = self._unpack_dataset(dataset)

		# DEBUG: dataset summary immediately after unpacking
		try:
			print("===== DATASET DEBUG (init) =====")
			print("X_train shape:", self.X_train.shape)
			print("y_train shape:", self.Y_train.shape)
			print("X_train dtype:", self.X_train.dtype)
			print("y_train dtype:", self.Y_train.dtype)
			try:
				print("X_train min/max:", np.min(self.X_train), np.max(self.X_train))
			except Exception as e:
				print("X_train min/max error:", e)
			# Print a small sample of labels in a safe way
			if getattr(self.Y_train, 'ndim', 1) == 2:
				print("y_train sample (first 5 columns):", self.Y_train[:, :5])
			else:
				print("y_train sample (first 5):", self.Y_train[:5])
		except Exception as e:
			print("Dataset debug (init) error:", e)

	def _unpack_dataset(self, dataset) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
		"""Normalize accepted dataset formats into (X_train, Y_train, X_val, Y_val)."""
		def _first_present(mapping, *keys):
			"""Return the first value whose key exists in the mapping, without boolean evaluation."""
			for key in keys:
				if key in mapping:
					return mapping[key]
			return None

		# Accept multiple dataset shapes and key naming conventions
		X_train = Y_train = X_val = Y_val = None
		if isinstance(dataset, dict):
			# case-insensitive key lookup
			lower_map = {k.lower(): v for k, v in dataset.items()}
			X_train = _first_present(lower_map, "x_train", "x", "inputs", "data", "vectors")
			Y_train = _first_present(lower_map, "y_train", "y", "labels")
			X_val = _first_present(lower_map, "x_val", "xval", "validation_x")
			Y_val = _first_present(lower_map, "y_val", "yval", "validation_y")
		elif isinstance(dataset, (tuple, list)):
			if len(dataset) == 2:
				X_train, Y_train = dataset
				X_val, Y_val = None, None
			elif len(dataset) == 4:
				X_train, Y_train, X_val, Y_val = dataset
			else:
				raise ValueError("dataset tuple/list must have length 2 or 4")
		else:
			raise TypeError("dataset must be dict or tuple/list")

		if X_train is None or Y_train is None:
			raise ValueError("X_train and Y_train are required in dataset")

		# Normalize X -> shape (784, n_samples)
		# Support: list of vectors, (784, n), (n, 784)
		try:
			# If X_train is a list of vectors
			if isinstance(X_train, (list, tuple)):
				vecs = [np.asarray(v).reshape(-1,) for v in X_train]
				# stack as columns
				arrX = np.column_stack(vecs)
			else:
				arrX = np.asarray(X_train)

			# If arrX has samples as rows (n_samples, 784), transpose
			if arrX.ndim == 2 and arrX.shape[0] != 784 and arrX.shape[1] == 784:
				arrX = arrX.T

			# If single vector of length 784 -> make shape (784,1)
			if arrX.ndim == 1 and arrX.shape[0] == 784:
				arrX = arrX.reshape(784, 1)
		except Exception as e:
			raise ValueError(f"Error normalizando X_train: {e}")

		# Normalize Y
		try:
			arrY = np.asarray(Y_train)
			# If arrY is 1D of labels (n_samples,), keep as-is
			if arrY.ndim == 1:
				# convert to shape (n_samples,) label indices — metrics accept this
				pass
			elif arrY.ndim == 2:
				# If one-hot with shape (n_classes, n_samples) OK
				# If one-hot with shape (n_samples, n_classes) transpose
				if arrY.shape[0] != 0 and arrY.shape[1] == 784:
					# unlikely shape, but guard
					pass
		except Exception as e:
			raise ValueError(f"Error normalizando Y_train: {e}")

		# DEBUG: final checks
		try:
			print("===== DATASET DEBUG (_unpack_dataset) =====")
			print("X_train final shape:", getattr(arrX, 'shape', None))
			print("Y_train final shape:", getattr(arrY, 'shape', None))
			print("X_train dtype:", getattr(arrX, 'dtype', None))
			print("Y_train dtype:", getattr(arrY, 'dtype', None))
			try:
				print("X_train min/max:", np.min(arrX), np.max(arrX))
			except Exception as e:
				print("X_train min/max error:", e)
			# class distribution
			try:
				if arrY.ndim == 2:
					counts = np.sum(arrY, axis=1).astype(int)
					print("class counts (one-hot):", counts.tolist())
				elif arrY.ndim == 1:
					counts = np.bincount(arrY.astype(int))
					print("class counts (labels):", counts.tolist())
			except Exception:
				pass
		except Exception as e:
			print("Dataset debug (_unpack_dataset) error:", e)

		return arrX, arrY, (
			np.asarray(X_val) if X_val is not None else None
		), (
			np.asarray(Y_val) if Y_val is not None else None
		)

	def train(self) -> TrainingHistory:
		"""
		Run full training over configured epochs.

		Returns:
			TrainingHistory object containing tracked metrics.
		"""
		append_log(
			f"Training started | epochs={self.epochs}, batch_size={self.batch_size}, lr={self.learning_rate}",
			str(self.log_dir / "training.log"),
		)

		# DEBUG: dataset summary before starting training loop
		try:
			print("===== DATASET DEBUG (before training) =====")
			print("X_train shape:", self.X_train.shape)
			print("y_train shape:", self.Y_train.shape)
			print("X_train dtype:", self.X_train.dtype)
			print("y_train dtype:", self.Y_train.dtype)
			try:
				print("X_train min/max:", np.min(self.X_train), np.max(self.X_train))
			except Exception as e:
				print("X_train min/max error:", e)
			if getattr(self.Y_train, 'ndim', 1) == 2:
				print("y_train sample (first 5 columns):", self.Y_train[:, :5])
			else:
				print("y_train sample (first 5):", self.Y_train[:5])
		except Exception as e:
			print("Dataset debug (before training) error:", e)

		# Safety: ensure dataset has samples
		try:
			if not hasattr(self.X_train, 'shape') or self.X_train.ndim != 2:
				raise ValueError(f"X_train tiene formato inesperado: {getattr(self.X_train, 'shape', None)}")
			n_samples = int(self.X_train.shape[1])
			print("Total imágenes procesadas (trainer):", n_samples)
			# print class distribution if available
			try:
				if getattr(self.Y_train, 'ndim', 0) == 2:
					counts = np.sum(self.Y_train, axis=1).astype(int)
					print("Distribución de clases (counts per class):", counts.tolist())
			except Exception:
				pass

			if n_samples == 0:
				raise ValueError("Dataset vacío, no hay muestras válidas. Deteniendo entrenamiento.")
		except Exception as e:
			# Re-raise with clear message
			raise

		for epoch in range(1, self.epochs + 1):
			# Check if training was requested to stop
			if hasattr(self, 'stop_requested_fn') and callable(self.stop_requested_fn):
				if self.stop_requested_fn():
					print(f"[Trainer] Stop requested at epoch {epoch}, aborting training")
					append_log(f"Training stopped at epoch {epoch}", str(self.log_dir / "training.log"))
					break

			epoch_loss, epoch_acc = self.train_one_epoch(epoch)

			self.history.add_epoch_metrics(
				epoch=epoch,
				loss=epoch_loss,
				accuracy=epoch_acc,
				learning_rate=self.learning_rate,
			)

			self.print_training_progress(epoch, epoch_loss, epoch_acc)

			# Save key epoch snapshots requested in requirements.
			if epoch in self.auto_save_epochs:
				self._save_weight_snapshot(epoch)

			# Export debug summary each epoch when debug=True.
			if self.debug:
				self._export_epoch_debug(epoch, epoch_loss, epoch_acc)

			# Optional automatic weight visualization refresh.
			self._refresh_weight_visualizer(epoch)

			# Optional automatic loss/accuracy graph refresh.
			self._refresh_loss_graph(epoch)

		self.save_training_logs()
		append_log("Training finished", str(self.log_dir / "training.log"))
		return self.history

	def train_one_epoch(self, epoch: int) -> Tuple[float, float]:
		"""
		Train over one full pass of the dataset (one epoch).

		Educational note:
		One epoch means every training sample has been used once
		(possibly in different mini-batches after shuffling).
		"""
		batch_manager = BatchManager(
			images=self.X_train,
			labels=self.Y_train,
			batch_size=self.batch_size,
			shuffle=True,
			seed=epoch,
		)

		losses = []
		accuracies = []

		for X_batch, Y_batch, batch_idx in batch_manager.iterate_batches():
			# Check for stop request during batch iteration
			if hasattr(self, 'stop_requested_fn') and callable(self.stop_requested_fn):
				if self.stop_requested_fn():
					print(f"[Trainer] Stop requested during epoch {epoch}, batch {batch_idx}")
					break

			batch_loss, batch_acc = self.train_one_batch(X_batch, Y_batch, epoch, batch_idx)
			losses.append(batch_loss)
			accuracies.append(batch_acc)

			self.global_iteration += 1
			self.history.add_iteration_metrics(self.global_iteration, batch_loss)

		epoch_loss = float(np.mean(losses)) if losses else 0.0

		# Accuracy can be estimated from full train pass for consistency.
		if hasattr(self.network, "forward_pass"):
			A_train, _ = self.network.forward_pass(self.X_train)
			epoch_acc = self.calculate_batch_accuracy(A_train, self.Y_train)
		else:
			epoch_acc = float(np.mean(accuracies)) if accuracies else 0.0

		return epoch_loss, epoch_acc

	def train_one_batch(self, X_batch: np.ndarray, Y_batch: np.ndarray, epoch: int, batch_idx: int) -> Tuple[float, float]:
		"""
		Execute one mini-batch training step:
		forward -> loss/acc -> backward -> update.
		"""
		def _get(cache_dict, *keys):
			for key in keys:
				if key in cache_dict and cache_dict[key] is not None:
					return cache_dict[key]
			return None

		A_output, cache = self.network.forward_pass(X_batch)
		batch_loss = self.calculate_batch_loss(A_output, Y_batch)
		batch_acc = self.calculate_batch_accuracy(A_output, Y_batch)

		# Optional educational debug logging: inspect the forward tensors.
		if self.debug and hasattr(self.logger, "log_forward_pass"):
			z_hidden = _get(cache, "z_hidden", "Z1")
			a_hidden = _get(cache, "a_hidden", "A1")
			z_output = _get(cache, "z_output", "Z2")
			a_output_cache = _get(cache, "a_output", "A2") if _get(cache, "a_output", "A2") is not None else A_output
			if z_hidden is not None and a_hidden is not None and z_output is not None:
				self.logger.log_forward_pass(epoch, X_batch, z_hidden, a_hidden, z_output, a_output_cache, sample_index=0)

		weights_before = self.network.get_weights().copy() if hasattr(self.network, "get_weights") else None

		gradients = self.network.backward_pass(cache, Y_batch)

		# Optional educational debug logging: reconstruct backprop signals for inspection.
		if self.debug and hasattr(self.logger, "log_backpropagation"):
			z_hidden = _get(cache, "z_hidden", "Z1")
			a_hidden = _get(cache, "a_hidden", "A1")
			W2 = weights_before["W_hidden_output"] if weights_before is not None else getattr(self.network, "W_hidden_output", None)
			if z_hidden is not None and a_hidden is not None and W2 is not None:
				dZ2 = A_output - Y_batch
				dA1 = np.dot(W2.T, dZ2)
				dZ1 = dA1 * Activations.sigmoid_derivative(Activations.sigmoid(z_hidden))
				self.logger.log_backpropagation(
					epoch,
					X_batch,
					a_hidden,
					dZ1,
					dZ2,
					gradients.get("dW_input_hidden"),
					gradients.get("db_hidden"),
					gradients.get("dW_hidden_output"),
					gradients.get("db_output"),
				)
		self.network.update_weights(gradients)

		if self.debug and weights_before is not None and hasattr(self.logger, "log_weight_updates"):
			weights_after = self.network.get_weights() if hasattr(self.network, "get_weights") else None
			if weights_after is not None:
				self.logger.log_weight_updates(
					epoch,
					weights_before["W_input_hidden"],
					weights_after["W_input_hidden"],
					weights_before["W_hidden_output"],
					weights_after["W_hidden_output"],
					weights_before["b_hidden"],
					weights_after["b_hidden"],
					weights_before["b_output"],
					weights_after["b_output"],
				)

		if self.debug and batch_idx == 0:
			# Save the first batch of each epoch for concise educational debugging.
			debug_payload = {
				"epoch": epoch,
				"batch_idx": batch_idx,
				"loss": batch_loss,
				"accuracy": batch_acc,
				"X_batch": X_batch,
				"Y_batch": Y_batch,
				"A_output": A_output,
				"gradients": gradients,
			}
			export_debug_step(
				debug_payload,
				str(self.export_dir / f"debug_epoch_{epoch:03d}_batch_{batch_idx:03d}.json"),
			)

		# Optional step-by-step debugger refresh after each batch.
		self._refresh_step_by_step_mode(epoch, batch_idx, batch_loss, batch_acc)

		return batch_loss, batch_acc

	def calculate_batch_loss(self, A_output: np.ndarray, Y_batch: np.ndarray) -> float:
		"""Compute batch loss using the dedicated loss-functions module."""
		return float(cross_entropy_loss(Y_batch, A_output))

	def calculate_batch_accuracy(self, A_output: np.ndarray, Y_batch: np.ndarray) -> float:
		"""Compute batch accuracy using project metrics module."""
		return float(self.metrics_module.accuracy(A_output, Y_batch))

	def save_training_logs(self) -> None:
		"""
		Persist logs, history, and a short textual report.

		Integrates with:
		- utils/file_utils.py for append/save helpers
		- visualization modules by exporting JSON history
		"""
		history_path = self.log_dir / "training_history.json"
		self.history.export_history(str(history_path))

		latest = self.history.get_latest_metrics()
		report = (
			"Educational Training Report\n"
			"--------------------------\n"
			f"Epochs: {self.epochs}\n"
			f"Batch size: {self.batch_size}\n"
			f"Learning rate: {self.learning_rate}\n"
			f"Final epoch: {latest['epoch']}\n"
			f"Final loss: {latest['loss']}\n"
			f"Final accuracy: {latest['accuracy']}\n"
		)
		save_report(report, str(self.log_dir / "training_report.txt"))
		# Also export the logger's human-readable debug report for manual inspection.
		if hasattr(self.logger, "save_debug_report"):
			self.logger.save_debug_report(str(self.log_dir / "debug_report.txt"), title="Training Debug Report")
		append_log("Saved training history and report", str(self.log_dir / "training.log"))

	def print_training_progress(self, epoch: int, loss: float, accuracy: float) -> None:
		"""
		Print concise progress line with epoch, loss and accuracy.

		This is intentionally always printed to satisfy the requirement of
		visible epoch progress during training.
		"""
		print(
			f"Epoch {epoch:3d}/{self.epochs} | "
			f"Loss: {loss:.6f} | Accuracy: {accuracy:.4f}"
		)

	def _save_weight_snapshot(self, epoch: int) -> None:
		"""Save weights to text files at epochs 1, 50 and 100."""
		if not hasattr(self.network, "get_weights"):
			append_log(
				f"Epoch {epoch}: get_weights() not available, skipping weight export",
				str(self.log_dir / "training.log"),
			)
			return

		weights = self.network.get_weights()
		epoch_dir = self.export_dir / f"weights_epoch_{epoch:03d}"
		ensure_directory_exists(str(epoch_dir))

		for name, matrix in weights.items():
			save_matrix_to_txt(
				matrix,
				str(epoch_dir / f"{name}.txt"),
				header=f"{name} at epoch {epoch}",
			)

		append_log(f"Saved weights snapshot for epoch {epoch}", str(self.log_dir / "training.log"))

	def _export_epoch_debug(self, epoch: int, loss: float, accuracy: float) -> None:
		"""Export compact per-epoch debug payload for educational inspection."""
		payload = {
			"epoch": epoch,
			"loss": float(loss),
			"accuracy": float(accuracy),
			"learning_rate": float(self.learning_rate),
			"latest_metrics": self.history.get_latest_metrics(),
		}
		export_debug_step(payload, str(self.export_dir / f"debug_epoch_{epoch:03d}.json"))

	def _refresh_weight_visualizer(self, epoch: int) -> None:
		"""Refresh an attached weight visualizer if the project provides one."""
		visualizer = getattr(self, "weight_visualizer", None)
		if visualizer is None:
			visualizer = getattr(self.network, "weight_visualizer", None)
		if visualizer is None:
			visualizer = getattr(self.network, "visualizer", None)

		if visualizer is None or not hasattr(visualizer, "on_epoch_end"):
			return

		try:
			visualizer.on_epoch_end(epoch=epoch, show=False, save=True, file_format="png")
		except Exception:
			# Visualization should never stop training.
			pass

	def _refresh_loss_graph(self, epoch: int) -> None:
		"""Refresh an attached loss graph if available."""
		graph = getattr(self, "loss_graph", None)
		if graph is None:
			graph = getattr(self.network, "loss_graph", None)
		if graph is None:
			graph = getattr(self.network, "graph_visualizer", None)

		if graph is None or not hasattr(graph, "on_epoch_end"):
			return

		try:
			graph.on_epoch_end(epoch=epoch, show=False, save=True, file_format="png")
		except Exception:
			# Graph updates should never interrupt training.
			pass

	def _refresh_step_by_step_mode(self, epoch: int, batch_idx: int, loss: float, accuracy: float) -> None:
		"""Refresh an attached step-by-step debugger if available."""
		mode = getattr(self, "step_by_step_mode", None)
		if mode is None:
			mode = getattr(self.network, "step_by_step_mode", None)
		if mode is None:
			mode = getattr(self.network, "debug_mode", None)

		if mode is None or not hasattr(mode, "on_batch_end"):
			return

		try:
			mode.on_batch_end(epoch=epoch, batch_idx=batch_idx, loss=loss, accuracy=accuracy, show=False)
		except Exception:
			# Debugger updates should never interrupt training.
			pass


if __name__ == "__main__":
	# Tiny runner/harness with a mock network to verify trainer flow without
	# requiring the full project runtime context.
	class _MockNetwork:
		def __init__(self):
			self.learning_rate = 0.01
			self.W_input_hidden = np.random.randn(4, 8) * 0.01
			self.b_hidden = np.zeros((4, 1))
			self.W_hidden_output = np.random.randn(3, 4) * 0.01
			self.b_output = np.zeros((3, 1))

		def forward_pass(self, X):
			# Simple stable softmax mock output
			z = np.random.randn(3, X.shape[1]) * 0.1
			exp = np.exp(z - np.max(z, axis=0, keepdims=True))
			a = exp / np.sum(exp, axis=0, keepdims=True)
			cache = {"X": X, "a_output": a, "a_hidden": np.random.randn(4, X.shape[1]), "z_hidden": np.random.randn(4, X.shape[1]), "W_hidden_output": self.W_hidden_output}
			return a, cache

		def backward_pass(self, cache, Y):
			return {
				"dW_input_hidden": np.zeros_like(self.W_input_hidden),
				"db_hidden": np.zeros_like(self.b_hidden),
				"dW_hidden_output": np.zeros_like(self.W_hidden_output),
				"db_output": np.zeros_like(self.b_output),
			}

		def update_weights(self, gradients):
			# No-op for smoke test
			return None

		def get_weights(self):
			return {
				"W_input_hidden": self.W_input_hidden,
				"b_hidden": self.b_hidden,
				"W_hidden_output": self.W_hidden_output,
				"b_output": self.b_output,
			}

	np.random.seed(7)
	X_demo = np.random.randn(8, 40)
	Y_idx = np.random.randint(0, 3, size=(40,))
	Y_demo = np.zeros((3, 40))
	Y_demo[Y_idx, np.arange(40)] = 1.0

	demo_trainer = Trainer(
		network=_MockNetwork(),
		dataset=(X_demo, Y_demo),
		learning_rate=0.01,
		epochs=2,
		batch_size=10,
		debug=True,
	)
	demo_trainer.train()
	print("Trainer smoke run completed.")
