"""
Loss and accuracy visualization for the educational neural network.

This module reads metrics from `training/training_history.py` and plots the
learning process over epochs. The goal is to help students see whether the
model is improving, oscillating, or overfitting.

The graph is intentionally simple and modular:
- loss vs epoch
- accuracy vs epoch
- live updates during training
- export to PNG/PDF
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

try:
	from training.training_history import TrainingHistory
except ImportError:
	from training_history import TrainingHistory  # type: ignore


class LossGraph:
	"""Plot training loss and accuracy over time."""

	def __init__(
		self,
		history: Optional[TrainingHistory] = None,
		export_dir: str = "exports/graphs",
		figsize: Tuple[int, int] = (12, 6),
		interactive: bool = True,
	) -> None:
		self.history = history or TrainingHistory()
		self.export_dir = Path(export_dir)
		self.export_dir.mkdir(parents=True, exist_ok=True)
		self.figsize = figsize
		self.interactive = bool(interactive)

		self.fig, self.ax_loss = plt.subplots(figsize=self.figsize)
		self.ax_accuracy = self.ax_loss.twinx()

		self._loss_line = None
		self._accuracy_line = None
		self._current_epoch_text = None

		if self.interactive:
			plt.ion()

	# ------------------------------------------------------------------
	# Data extraction
	# ------------------------------------------------------------------
	def _get_epoch_data(self):
		epochs = np.asarray(getattr(self.history, "epoch_history", []), dtype=float)
		losses = np.asarray(getattr(self.history, "loss_history", []), dtype=float)
		accuracies = np.asarray(getattr(self.history, "accuracy_history", []), dtype=float)
		return epochs, losses, accuracies

	def _latest_epoch_label(self) -> str:
		latest = self.history.get_latest_metrics() if hasattr(self.history, "get_latest_metrics") else {}
		epoch = latest.get("epoch")
		if epoch is None:
			return "Epoch: N/A"
		return f"Epoch actual: {epoch}"

	# ------------------------------------------------------------------
	# Plotting API
	# ------------------------------------------------------------------
	def plot_loss(self, show: bool = True, save: bool = False, file_format: str = "png"):
		"""Plot loss versus epoch."""
		epochs, losses, _ = self._get_epoch_data()

		self.ax_loss.clear()
		self.ax_loss.plot(epochs, losses, color="#ef4444", marker="o", linewidth=2, label="Loss")
		self.ax_loss.set_title("Training Loss", fontsize=14)
		self.ax_loss.set_xlabel("Epoch")
		self.ax_loss.set_ylabel("Loss")
		self.ax_loss.grid(True, alpha=0.25)
		self.ax_loss.legend(loc="upper right")

		self._add_epoch_annotation()
		self.fig.tight_layout()

		if save:
			self.save_graph("loss_graph", file_format=file_format)
		if show:
			plt.show(block=False)
			if self.interactive:
				plt.pause(0.001)
		return self.fig, self.ax_loss

	def plot_accuracy(self, show: bool = True, save: bool = False, file_format: str = "png"):
		"""Plot accuracy versus epoch."""
		epochs, _, accuracies = self._get_epoch_data()

		self.ax_accuracy.clear()
		self.ax_accuracy.plot(epochs, accuracies, color="#2563eb", marker="s", linewidth=2, label="Accuracy")
		self.ax_accuracy.set_title("Training Accuracy", fontsize=14)
		self.ax_accuracy.set_xlabel("Epoch")
		self.ax_accuracy.set_ylabel("Accuracy")
		self.ax_accuracy.set_ylim(0.0, 1.05)
		self.ax_accuracy.grid(True, alpha=0.25)
		self.ax_accuracy.legend(loc="lower right")

		self._add_epoch_annotation()
		self.fig.tight_layout()

		if save:
			self.save_graph("accuracy_graph", file_format=file_format)
		if show:
			plt.show(block=False)
			if self.interactive:
				plt.pause(0.001)
		return self.fig, self.ax_accuracy

	def update_graph(self, history: Optional[TrainingHistory] = None, show: bool = True, save: bool = True, file_format: str = "png"):
		"""Refresh both curves using the current training history."""
		if history is not None:
			self.history = history

		epochs, losses, accuracies = self._get_epoch_data()

		self.ax_loss.clear()
		self.ax_accuracy.clear()

		self._loss_line = self.ax_loss.plot(epochs, losses, color="#ef4444", marker="o", linewidth=2, label="Loss")[0]
		self._accuracy_line = self.ax_accuracy.plot(epochs, accuracies, color="#2563eb", marker="s", linewidth=2, label="Accuracy")[0]

		self.ax_loss.set_title("Training Loss and Accuracy", fontsize=15)
		self.ax_loss.set_xlabel("Epoch")
		self.ax_loss.set_ylabel("Loss", color="#ef4444")
		self.ax_accuracy.set_ylabel("Accuracy", color="#2563eb")
		self.ax_loss.tick_params(axis="y", labelcolor="#ef4444")
		self.ax_accuracy.tick_params(axis="y", labelcolor="#2563eb")
		self.ax_loss.grid(True, alpha=0.25)

		self._add_epoch_annotation()

		handles = [self._loss_line, self._accuracy_line]
		labels = [h.get_label() for h in handles]
		self.ax_loss.legend(handles, labels, loc="upper center")

		self.fig.tight_layout()

		if save:
			self.save_graph("loss_accuracy_graph", file_format=file_format)
		if show:
			plt.show(block=False)
			if self.interactive:
				plt.pause(0.001)

		return self.fig, (self.ax_loss, self.ax_accuracy)

	def save_graph(self, filename: str = "loss_accuracy_graph", file_format: str = "png") -> Path:
		"""Save the current figure to exports/graphs/ as PNG or PDF."""
		fmt = (file_format or "png").lower().lstrip(".")
		if fmt not in {"png", "pdf"}:
			raise ValueError("file_format must be 'png' or 'pdf'")

		path = self.export_dir / f"{filename}.{fmt}"
		self.fig.savefig(path, dpi=200, bbox_inches="tight")
		return path

	# ------------------------------------------------------------------
	# Trainer/network integration
	# ------------------------------------------------------------------
	def on_epoch_end(self, epoch: int, show: bool = False, save: bool = True, file_format: str = "png"):
		"""Convenience hook for Trainer to call automatically each epoch."""
		latest = self.history.get_latest_metrics() if hasattr(self.history, "get_latest_metrics") else {}
		if latest.get("epoch") != epoch:
			# The graph reads from history, so no manual mutation is needed.
			pass
		return self.update_graph(show=show, save=save, file_format=file_format)

	def attach_history(self, history: TrainingHistory) -> None:
		"""Replace the tracked history object."""
		self.history = history

	def _add_epoch_annotation(self) -> None:
		"""Show the latest epoch on the graph for quick inspection."""
		if self._current_epoch_text is not None:
			try:
				self._current_epoch_text.remove()
			except Exception:
				pass

		self._current_epoch_text = self.ax_loss.text(
			0.99,
			0.02,
			self._latest_epoch_label(),
			transform=self.ax_loss.transAxes,
			ha="right",
			va="bottom",
			fontsize=10,
			bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#9ca3af", alpha=0.9),
		)


if __name__ == "__main__":
	# Quick smoke test with synthetic metrics.
	history = TrainingHistory()
	for epoch in range(1, 6):
		history.add_epoch_metrics(epoch, loss=1.0 / epoch, accuracy=epoch / 10.0, learning_rate=0.01)

	graph = LossGraph(history, interactive=False)
	graph.update_graph(show=False, save=False)
	print("LossGraph smoke test completed.")
