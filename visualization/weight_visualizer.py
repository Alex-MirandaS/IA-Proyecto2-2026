"""
Weight visualization utilities for the educational neural network.

This module focuses on the learnable matrices of the MLP:
- input -> hidden weights
- hidden -> output weights

The goal is to help students see learning as a visual change in matrices.
Positive values appear in blue, negative values in red, and magnitude is
encoded by intensity. The module is intentionally lightweight and can be used
from notebooks, the trainer loop, or manual debugging sessions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import TwoSlopeNorm

try:
	from neural_network.debug_logger import DebugLogger
except ImportError:
	from debug_logger import DebugLogger  # type: ignore


@dataclass
class WeightSnapshot:
	"""Snapshot of the network weights at a given training step."""

	epoch: Optional[int]
	input_hidden: Optional[np.ndarray]
	hidden_output: Optional[np.ndarray]


class WeightVisualizer:
	"""Visualize and track MLP weight matrices over time."""

	def __init__(
		self,
		network,
		logger: Optional[DebugLogger] = None,
		export_dir: str = "exports/graphs",
		cmap: str = "bwr",
		figsize: Tuple[int, int] = (14, 6),
		interactive: bool = True,
	) -> None:
		if network is None:
			raise ValueError("network is required")

		self.network = network
		self.logger = logger
		self.export_dir = Path(export_dir)
		self.export_dir.mkdir(parents=True, exist_ok=True)
		self.cmap = cmap
		self.figsize = figsize
		self.interactive = bool(interactive)

		self.initial_weights = self._get_weights_snapshot(epoch=None)
		self.current_weights = self._clone_snapshot(self.initial_weights)
		self.history: List[WeightSnapshot] = [self._clone_snapshot(self.initial_weights)]

		if self.interactive:
			plt.ion()

	# ------------------------------------------------------------------
	# Public API
	# ------------------------------------------------------------------
	def plot_input_hidden_weights(self, weights: Optional[np.ndarray] = None, show: bool = True, save: bool = False, file_format: str = "png"):
		"""Plot the input -> hidden weight matrix as a heatmap."""
		matrix = self._resolve_matrix(weights, "input_hidden")
		return self._plot_heatmap(
			matrix,
			title="Input → Hidden Weights",
			subtitle="784 × 64 weight matrix",
			filename="input_hidden_weights",
			show=show,
			save=save,
			file_format=file_format,
		)

	def plot_hidden_output_weights(self, weights: Optional[np.ndarray] = None, show: bool = True, save: bool = False, file_format: str = "png"):
		"""Plot the hidden -> output weight matrix as a heatmap."""
		matrix = self._resolve_matrix(weights, "hidden_output")
		return self._plot_heatmap(
			matrix,
			title="Hidden → Output Weights",
			subtitle="64 × 10 weight matrix",
			filename="hidden_output_weights",
			show=show,
			save=save,
			file_format=file_format,
		)

	def compare_weights(self, show: bool = True, save: bool = False, file_format: str = "png"):
		"""Compare initial and current weights side by side."""
		fig, axes = plt.subplots(2, 3, figsize=(18, 10))
		fig.patch.set_facecolor("white")

		initial_ih = self.initial_weights.input_hidden
		current_ih = self.current_weights.input_hidden
		initial_ho = self.initial_weights.hidden_output
		current_ho = self.current_weights.hidden_output

		self._plot_heatmap_into(
			axes[0, 0], initial_ih, "Initial Input → Hidden", "", show_colorbar=False
		)
		self._plot_heatmap_into(
			axes[0, 1], current_ih, "Current Input → Hidden", "", show_colorbar=False
		)
		self._plot_heatmap_into(
			axes[0, 2], self._diff(initial_ih, current_ih), "Δ Input → Hidden", "", center_zero=True, show_colorbar=False
		)

		self._plot_heatmap_into(
			axes[1, 0], initial_ho, "Initial Hidden → Output", "", show_colorbar=False
		)
		self._plot_heatmap_into(
			axes[1, 1], current_ho, "Current Hidden → Output", "", show_colorbar=False
		)
		self._plot_heatmap_into(
			axes[1, 2], self._diff(initial_ho, current_ho), "Δ Hidden → Output", "", center_zero=True, show_colorbar=False
		)

		self._annotate_comparison_figure(fig)
		fig.tight_layout()

		if save:
			self._save_figure(fig, "weights_comparison", file_format)
		if show:
			plt.show(block=False)
			if self.interactive:
				plt.pause(0.001)
		return fig, axes

	def animate_weight_updates(self, interval: int = 750, repeat: bool = True, show: bool = True):
		"""Animate the evolution of weights across recorded epochs."""
		if not self.history:
			self.record_epoch()

		fig, axes = plt.subplots(1, 2, figsize=(16, 6))
		fig.patch.set_facecolor("white")

		def _frame_index(frame: int) -> int:
			return int(frame % len(self.history))

		def update(frame):
			snapshot = self.history[_frame_index(frame)]
			self._plot_heatmap_into(axes[0], snapshot.input_hidden, f"Epoch {snapshot.epoch if snapshot.epoch is not None else 'N/A'} - Input → Hidden", "", show_colorbar=False)
			self._plot_heatmap_into(axes[1], snapshot.hidden_output, f"Epoch {snapshot.epoch if snapshot.epoch is not None else 'N/A'} - Hidden → Output", "", show_colorbar=False)
			fig.suptitle("Weight evolution during training", fontsize=14)
			return axes

		animation = FuncAnimation(fig, update, interval=interval, repeat=repeat, frames=max(len(self.history), 1))
		if show:
			plt.show(block=False)
			if self.interactive:
				plt.pause(0.001)
		return animation

	def export_weight_heatmap(self, layer: str = "input_hidden", file_format: str = "png") -> Path:
		"""Export a single heatmap to PNG or PDF inside exports/graphs/."""
		layer_key = (layer or "input_hidden").lower()
		if layer_key in {"input_hidden", "w1", "hidden1"}:
			matrix = self.current_weights.input_hidden
			filename = "input_hidden_weights"
			title = "Input → Hidden Weights"
			subtitle = "Exported heatmap"
		elif layer_key in {"hidden_output", "w2", "output"}:
			matrix = self.current_weights.hidden_output
			filename = "hidden_output_weights"
			title = "Hidden → Output Weights"
			subtitle = "Exported heatmap"
		else:
			raise ValueError("layer must be 'input_hidden' or 'hidden_output'")

		fig, _ = self._plot_heatmap(
			matrix,
			title=title,
			subtitle=subtitle,
			filename=filename,
			show=False,
			save=True,
			file_format=file_format,
		)
		plt.close(fig)
		return self._output_path(filename, file_format)

	def refresh(self, epoch: Optional[int] = None, show: bool = False, save: bool = False, file_format: str = "png"):
		"""Refresh internal state from the network and optionally redraw/export."""
		self.record_epoch(epoch=epoch)
		if self.logger is not None:
			self._log_statistics(epoch)

		if save:
			self.export_weight_heatmap("input_hidden", file_format=file_format)
			self.export_weight_heatmap("hidden_output", file_format=file_format)

		if show:
			return self.compare_weights(show=show, save=False, file_format=file_format)
		return self.current_weights

	def record_epoch(self, epoch: Optional[int] = None) -> WeightSnapshot:
		"""Capture the current weights and store them in history."""
		snapshot = self._get_weights_snapshot(epoch=epoch)
		self.current_weights = self._clone_snapshot(snapshot)
		self.history.append(self._clone_snapshot(snapshot))
		return snapshot

	def on_epoch_end(self, epoch: int, show: bool = False, save: bool = True, file_format: str = "png"):
		"""Convenience hook for Trainer to call automatically each epoch."""
		return self.refresh(epoch=epoch, show=show, save=save, file_format=file_format)

	# ------------------------------------------------------------------
	# Internal extraction helpers
	# ------------------------------------------------------------------
	def _get_weights_snapshot(self, epoch: Optional[int]) -> WeightSnapshot:
		weights = self._extract_weights_from_network()
		return WeightSnapshot(
			epoch=epoch,
			input_hidden=weights.get("W_input_hidden"),
			hidden_output=weights.get("W_hidden_output"),
		)

	def _extract_weights_from_network(self) -> Dict[str, Optional[np.ndarray]]:
		if hasattr(self.network, "get_weights"):
			try:
				weights = self.network.get_weights() or {}
			except Exception:
				weights = {}
		else:
			weights = {}

		hidden_layer = getattr(self.network, "hidden_layer", None)
		output_layer = getattr(self.network, "output_layer", None)

		return {
			"W_input_hidden": self._as_array(weights.get("W_input_hidden", getattr(hidden_layer, "weights", None))),
			"W_hidden_output": self._as_array(weights.get("W_hidden_output", getattr(output_layer, "weights", None))),
		}

	@staticmethod
	def _as_array(value) -> Optional[np.ndarray]:
		if value is None:
			return None
		return np.asarray(value)

	@staticmethod
	def _clone_snapshot(snapshot: WeightSnapshot) -> WeightSnapshot:
		return WeightSnapshot(
			epoch=snapshot.epoch,
			input_hidden=None if snapshot.input_hidden is None else np.asarray(snapshot.input_hidden).copy(),
			hidden_output=None if snapshot.hidden_output is None else np.asarray(snapshot.hidden_output).copy(),
		)

	def _resolve_matrix(self, weights: Optional[np.ndarray], layer: str) -> np.ndarray:
		if weights is not None:
			return np.asarray(weights)

		if layer == "input_hidden":
			matrix = self.current_weights.input_hidden
		elif layer == "hidden_output":
			matrix = self.current_weights.hidden_output
		else:
			raise ValueError("layer must be 'input_hidden' or 'hidden_output'")

		if matrix is None:
			raise ValueError(f"No weights available for {layer}")
		return np.asarray(matrix)

	def _diff(self, initial: Optional[np.ndarray], current: Optional[np.ndarray]) -> np.ndarray:
		if initial is None or current is None:
			raise ValueError("Both initial and current weights are required for comparison")
		return np.asarray(current) - np.asarray(initial)

	def _plot_heatmap(
		self,
		matrix: np.ndarray,
		title: str,
		subtitle: str,
		filename: str,
		show: bool = True,
		save: bool = False,
		file_format: str = "png",
	):
		fig, ax = plt.subplots(figsize=self.figsize)
		fig.patch.set_facecolor("white")
		self._plot_heatmap_into(ax, matrix, title, subtitle, show_colorbar=True)
		fig.tight_layout()

		if save:
			self._save_figure(fig, filename, file_format)
		if show:
			plt.show(block=False)
			if self.interactive:
				plt.pause(0.001)
		return fig, ax

	def _plot_heatmap_into(
		self,
		ax,
		matrix: Optional[np.ndarray],
		title: str,
		subtitle: str,
		center_zero: bool = True,
		show_colorbar: bool = True,
	):
		ax.clear()
		ax.set_facecolor("white")
		ax.set_title(title, fontsize=13, pad=10)
		ax.set_xlabel(subtitle)
		ax.set_ylabel("Neuron index")

		if matrix is None:
			ax.text(0.5, 0.5, "No weights available", ha="center", va="center", transform=ax.transAxes)
			ax.set_xticks([])
			ax.set_yticks([])
			return ax

		arr = np.asarray(matrix)
		if arr.ndim != 2:
			raise ValueError("Weight matrices must be 2D")

		if center_zero:
			vmax = float(np.max(np.abs(arr))) if arr.size else 1.0
			vmax = vmax if vmax > 0 else 1.0
			norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
		else:
			norm = None

		im = ax.imshow(arr, aspect="auto", cmap=self.cmap, norm=norm, interpolation="nearest")
		ax.set_xticks([])
		ax.set_yticks([])

		if show_colorbar:
			cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
			cbar.set_label("Weight value", rotation=270, labelpad=15)

		return ax

	def _annotate_comparison_figure(self, fig) -> None:
		lines = ["Weight comparison", "Blue = positive, red = negative, intensity = magnitude"]
		if self.initial_weights.input_hidden is not None and self.current_weights.input_hidden is not None:
			delta_ih = np.mean(np.abs(self.current_weights.input_hidden - self.initial_weights.input_hidden))
			lines.append(f"Mean |ΔW_input_hidden|: {delta_ih:.6e}")
		if self.initial_weights.hidden_output is not None and self.current_weights.hidden_output is not None:
			delta_ho = np.mean(np.abs(self.current_weights.hidden_output - self.initial_weights.hidden_output))
			lines.append(f"Mean |ΔW_hidden_output|: {delta_ho:.6e}")

		fig.suptitle("\n".join(lines), fontsize=14, y=0.99)

	def _save_figure(self, fig, filename: str, file_format: str) -> Path:
		path = self._output_path(filename, file_format)
		fig.savefig(path, dpi=200, bbox_inches="tight")
		return path

	def _output_path(self, filename: str, file_format: str) -> Path:
		fmt = (file_format or "png").lower().lstrip(".")
		if fmt not in {"png", "pdf"}:
			raise ValueError("file_format must be 'png' or 'pdf'")
		return self.export_dir / f"{filename}.{fmt}"

	def _log_statistics(self, epoch: Optional[int]) -> None:
		if self.logger is None:
			return

		w1 = self.current_weights.input_hidden
		w2 = self.current_weights.hidden_output
		if w1 is None or w2 is None:
			return

		if hasattr(self.logger, "log_weight_statistics"):
			try:
				self.logger.log_weight_statistics(epoch if epoch is not None else -1, w1, np.zeros((1, 1)), w2, np.zeros((1, 1)))
			except Exception:
				pass


if __name__ == "__main__":
	# Smoke example: the class is designed to be used with a real NeuralNetwork.
	print("WeightVisualizer module loaded.")
