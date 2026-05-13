"""
Step-by-step mathematical debugger for the educational neural network.

This module turns one training example into a sequence of explanatory steps:
- forward propagation
- activations
- softmax
- loss
- backpropagation
- deltas
- gradients
- weight update

It is intentionally pedagogical. The purpose is not speed, but clarity.
The class can be used interactively with Matplotlib and also attached to the
trainer to refresh its view during training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, RadioButtons

try:
	from neural_network.forward import ForwardPropagation
	from neural_network.backpropagation import Backpropagation
	from neural_network.optimizer import GradientDescentOptimizer
	from neural_network.metrics import Metrics
	from neural_network.debug_logger import DebugLogger
	from neural_network.loss_functions import cross_entropy_loss
except ImportError:
	from forward import ForwardPropagation  # type: ignore
	from backpropagation import Backpropagation  # type: ignore
	from optimizer import GradientDescentOptimizer  # type: ignore
	from metrics import Metrics  # type: ignore
	from debug_logger import DebugLogger  # type: ignore
	from loss_functions import cross_entropy_loss  # type: ignore

try:
	from utils import matrix_utils
	from utils import math_utils
except ImportError:
	import matrix_utils  # type: ignore
	import math_utils  # type: ignore


@dataclass
class StepRecord:
	"""One educational step in the computation chain."""

	name: str
	operation: str
	formula: str
	matrices: Dict[str, np.ndarray]
	result: Any
	note: str = ""


class StepByStepMode:
	"""A visual, step-by-step debugger for the MLP workflow."""

	def __init__(
		self,
		network,
		logger: Optional[DebugLogger] = None,
		export_dir: str = "exports/graphs",
		figsize: Tuple[int, int] = (18, 10),
		speed: str = "manual",
		interval_ms: int = 900,
		interactive: bool = True,
	) -> None:
		if network is None:
			raise ValueError("network is required")

		self.network = network
		self.logger = logger or DebugLogger(verbose=False)
		self.export_dir = Path(export_dir)
		self.export_dir.mkdir(parents=True, exist_ok=True)
		self.figsize = figsize
		self.interval_ms = int(interval_ms)
		self.interactive = bool(interactive)
		self.speed = self._normalize_speed(speed)

		self.forward_module = ForwardPropagation()
		self.backprop_module = Backpropagation()
		self.optimizer = GradientDescentOptimizer(getattr(network, "learning_rate", 0.01))
		self.metrics = Metrics

		self.fig = None
		self.ax_info = None
		self.ax_matrix = None
		self.ax_overview = None
		self.ax_controls = None
		self._buttons: Dict[str, Any] = {}
		self._radio = None
		self._animation = None

		self.steps: List[StepRecord] = []
		self.current_step_index = 0
		self.is_playing = False
		self._session: Dict[str, Any] = {}

		if self.interactive:
			plt.ion()

	# ------------------------------------------------------------------
	# Session preparation
	# ------------------------------------------------------------------
	def prepare_session(self, X: np.ndarray, Y: np.ndarray) -> List[StepRecord]:
		"""Build the step list for a single batch or sample."""
		if not isinstance(X, np.ndarray) or not isinstance(Y, np.ndarray):
			raise TypeError("X and Y must be numpy arrays")

		self._session = {"X": np.asarray(X), "Y": np.asarray(Y)}

		# Snapshot current weights so the debugger does not disturb training.
		weights_before = self._get_weights_snapshot()

		A_output, cache = self.network.forward_pass(X)
		gradients = self.network.backward_pass(cache, Y)
		loss_value = cross_entropy_loss(Y, A_output)
		accuracy_value = self.metrics.accuracy(A_output, Y)

		updated_weights = self._apply_update_to_snapshot(weights_before, gradients)

		hidden_layer = getattr(self.network, "hidden_layer", None)
		output_layer = getattr(self.network, "output_layer", None)
		z_hidden = self._get_cache_value(cache, "z_hidden", "Z1")
		a_hidden = self._get_cache_value(cache, "a_hidden", "A1")
		z_output = self._get_cache_value(cache, "z_output", "Z2")
		a_output = self._get_cache_value(cache, "a_output", "A2")

		dZ2 = gradients.get("dW_hidden_output")
		dW2 = gradients.get("dW_hidden_output")
		db2 = gradients.get("db_output")
		dW1 = gradients.get("dW_input_hidden")
		db1 = gradients.get("db_hidden")

		# If the backprop module exposed deltas, prefer them for pedagogical clarity.
		bp_deltas = getattr(self.network.backprop, "deltas", {}) if hasattr(self.network, "backprop") else {}
		dZ2 = bp_deltas.get("dZ2", dZ2)
		dZ1 = bp_deltas.get("dZ1", None)

		self.steps = [
			StepRecord(
				name="Input Layer",
				operation="Load input matrix",
				formula="X ∈ ℝ^(input_size × m)",
				matrices={"X": X},
				result={"shape": tuple(X.shape), "summary": matrix_utils.matrix_statistics(X) if X.size else {}},
				note="The network receives normalized input values.",
			),
			StepRecord(
				name="Hidden Layer - Linear Step",
				operation="Weighted sum",
				formula="Z1 = W1 @ X + b1",
				matrices={
					"W1": weights_before["W_input_hidden"],
					"X": X,
					"b1": weights_before["b_hidden"],
					"Z1": z_hidden,
				},
				result={"shape": tuple(z_hidden.shape) if z_hidden is not None else None, "sample": self._sample_value(z_hidden)},
				note="The weighted sum mixes each input feature with learned coefficients.",
			),
			StepRecord(
				name="Hidden Layer - Activation",
				operation="Sigmoid activation",
				formula="A1 = σ(Z1)",
				matrices={"Z1": z_hidden, "A1": a_hidden},
				result={"shape": tuple(a_hidden.shape) if a_hidden is not None else None, "sample": self._sample_value(a_hidden)},
				note="Sigmoid converts linear scores into bounded activations.",
			),
			StepRecord(
				name="Output Layer - Linear Step",
				operation="Weighted sum",
				formula="Z2 = W2 @ A1 + b2",
				matrices={
					"W2": weights_before["W_hidden_output"],
					"A1": a_hidden,
					"b2": weights_before["b_output"],
					"Z2": z_output,
				},
				result={"shape": tuple(z_output.shape) if z_output is not None else None, "sample": self._sample_value(z_output)},
				note="The output layer produces class logits before softmax.",
			),
			StepRecord(
				name="Output Layer - Softmax",
				operation="Probability normalization",
				formula="A2 = softmax(Z2)",
				matrices={"Z2": z_output, "A2": a_output},
				result={
					"shape": tuple(a_output.shape) if a_output is not None else None,
					"sample": self._sample_value(a_output),
					"sum_first_sample": float(np.sum(a_output[:, 0])) if isinstance(a_output, np.ndarray) and a_output.ndim == 2 else None,
				},
				note="Softmax turns logits into class probabilities that sum to 1.",
			),
			StepRecord(
				name="Loss",
				operation="Cross-entropy",
				formula="L = -mean(sum(Y * log(A2)))",
				matrices={"Y": Y, "A2": a_output},
				result={"loss": float(loss_value)},
				note="Loss measures how far predictions are from the target labels.",
			),
			StepRecord(
				name="Backpropagation - Output Delta",
				operation="Output error signal",
				formula="dZ2 = A2 - Y",
				matrices={"A2": a_output, "Y": Y, "dZ2": dZ2},
				result={"shape": tuple(dZ2.shape) if isinstance(dZ2, np.ndarray) else None, "sample": self._sample_value(dZ2)},
				note="This delta is the starting point for the chain rule.",
			),
			StepRecord(
				name="Backpropagation - Output Gradients",
				operation="Gradients of W2 and b2",
				formula="dW2 = (1/m) dZ2 @ A1.T; db2 = (1/m) sum(dZ2)",
				matrices={"dZ2": dZ2, "A1": a_hidden, "dW2": dW2, "db2": db2},
				result={"dW2_shape": tuple(dW2.shape) if isinstance(dW2, np.ndarray) else None, "db2_shape": tuple(db2.shape) if isinstance(db2, np.ndarray) else None},
				note="These gradients tell the optimizer how to update the output layer.",
			),
			StepRecord(
				name="Backpropagation - Hidden Delta",
				operation="Error propagation to hidden layer",
				formula="dA1 = W2.T @ dZ2; dZ1 = dA1 * σ'(Z1)",
				matrices={"W2": weights_before["W_hidden_output"], "dZ2": dZ2, "dZ1": dZ1},
				result={"shape": tuple(dZ1.shape) if isinstance(dZ1, np.ndarray) else None, "sample": self._sample_value(dZ1)},
				note="The hidden layer receives the error via the transpose of W2.",
			),
			StepRecord(
				name="Backpropagation - Hidden Gradients",
				operation="Gradients of W1 and b1",
				formula="dW1 = (1/m) dZ1 @ X.T; db1 = (1/m) sum(dZ1)",
				matrices={"dZ1": dZ1, "X": X, "dW1": dW1, "db1": db1},
				result={"dW1_shape": tuple(dW1.shape) if isinstance(dW1, np.ndarray) else None, "db1_shape": tuple(db1.shape) if isinstance(db1, np.ndarray) else None},
				note="These gradients update the first layer's parameters.",
			),
			StepRecord(
				name="Weight Update",
				operation="Gradient descent",
				formula="W := W - α dW; b := b - α db",
				matrices={
					"W1_before": weights_before["W_input_hidden"],
					"W1_after": updated_weights["W_input_hidden"],
					"W2_before": weights_before["W_hidden_output"],
					"W2_after": updated_weights["W_hidden_output"],
				},
				result={"updated": True},
				note="The optimizer moves parameters opposite to the gradient direction.",
			),
			StepRecord(
				name="Evaluation Snapshot",
				operation="Predictions and accuracy",
				formula="ŷ = argmax(A2)",
				matrices={"A2": a_output, "Y": Y},
				result={"accuracy": float(accuracy_value)},
				note="This final check summarizes how well the current pass performed.",
			),
		]

		self.current_step_index = 0
		self._ensure_figure()
		self._render_current_step()
		return self.steps

	# ------------------------------------------------------------------
	# Step navigation API
	# ------------------------------------------------------------------
	def next_step(self):
		"""Advance to the next educational step."""
		if not self.steps:
			return None
		self.current_step_index = min(self.current_step_index + 1, len(self.steps) - 1)
		self._render_current_step()
		return self.current_step()

	def previous_step(self):
		"""Go back to the previous educational step."""
		if not self.steps:
			return None
		self.current_step_index = max(self.current_step_index - 1, 0)
		self._render_current_step()
		return self.current_step()

	def play(self):
		"""Start automatic step playback."""
		if not self.steps:
			return None

		self.is_playing = True
		self._ensure_figure()

		if self._animation is not None:
			try:
				self._animation.event_source.stop()
			except Exception:
				pass

		self._animation = FuncAnimation(self.fig, self._play_frame, interval=self.interval_ms, blit=False)
		if self.interactive:
			plt.show(block=False)
			plt.pause(0.001)
		return self._animation

	def pause(self):
		"""Pause automatic playback."""
		self.is_playing = False
		if self._animation is not None:
			try:
				self._animation.event_source.stop()
			except Exception:
				pass
		return self.current_step()

	def reset(self):
		"""Return to the first step and stop playback."""
		self.is_playing = False
		self.current_step_index = 0
		self._render_current_step()
		return self.current_step()

	def current_step(self) -> Optional[StepRecord]:
		"""Return the currently selected step."""
		if not self.steps:
			return None
		return self.steps[self.current_step_index]

	# ------------------------------------------------------------------
	# Training integration
	# ------------------------------------------------------------------
	def on_batch_end(self, epoch: int, batch_idx: int, loss: float, accuracy: float, show: bool = False):
		"""Optional hook for Trainer to keep the debugger synchronized."""
		if not self.steps:
			return None
		self._update_status(epoch=epoch, batch_idx=batch_idx, loss=loss, accuracy=accuracy)
		if show:
			self._render_current_step()
		return self.current_step()

	def on_epoch_end(self, epoch: int, show: bool = False):
		"""Optional hook for Trainer to keep the debugger synchronized."""
		if not self.steps:
			return None
		self._update_status(epoch=epoch)
		if show:
			self._render_current_step()
		return self.current_step()

	# ------------------------------------------------------------------
	# Rendering
	# ------------------------------------------------------------------
	def _ensure_figure(self) -> None:
		if self.fig is not None:
			return

		self.fig = plt.figure(figsize=self.figsize)
		gs = self.fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], width_ratios=[1.1, 1.0])
		self.ax_info = self.fig.add_subplot(gs[0, 0])
		self.ax_matrix = self.fig.add_subplot(gs[0, 1])
		self.ax_overview = self.fig.add_subplot(gs[1, 0])
		self.ax_controls = self.fig.add_subplot(gs[1, 1])
		self.fig.subplots_adjust(bottom=0.12, wspace=0.25, hspace=0.30)

		self._build_controls()

	def _build_controls(self) -> None:
		"""Create basic Matplotlib controls for stepping through the debugger."""
		if self.fig is None:
			return

		btn_prev_ax = self.fig.add_axes([0.08, 0.03, 0.10, 0.05])
		btn_next_ax = self.fig.add_axes([0.19, 0.03, 0.10, 0.05])
		btn_play_ax = self.fig.add_axes([0.30, 0.03, 0.10, 0.05])
		btn_pause_ax = self.fig.add_axes([0.41, 0.03, 0.10, 0.05])
		btn_reset_ax = self.fig.add_axes([0.52, 0.03, 0.10, 0.05])
		radio_ax = self.fig.add_axes([0.80, 0.02, 0.15, 0.10])

		self._buttons["prev"] = Button(btn_prev_ax, "Previous")
		self._buttons["next"] = Button(btn_next_ax, "Next")
		self._buttons["play"] = Button(btn_play_ax, "Play")
		self._buttons["pause"] = Button(btn_pause_ax, "Pause")
		self._buttons["reset"] = Button(btn_reset_ax, "Reset")

		self._buttons["prev"].on_clicked(lambda _event: self.previous_step())
		self._buttons["next"].on_clicked(lambda _event: self.next_step())
		self._buttons["play"].on_clicked(lambda _event: self.play())
		self._buttons["pause"].on_clicked(lambda _event: self.pause())
		self._buttons["reset"].on_clicked(lambda _event: self.reset())

		self._radio = RadioButtons(radio_ax, ("manual", "slow", "fast"), active=0)
		self._radio.on_clicked(self._set_speed_from_radio)

	def _render_current_step(self) -> None:
		if self.fig is None:
			self._ensure_figure()

		step = self.current_step()
		if step is None:
			return

		self._draw_info_panel(step)
		self._draw_matrix_panel(step)
		self._draw_overview_panel(step)
		self.fig.canvas.draw_idle()
		if self.interactive:
			plt.pause(0.001)

	def _draw_info_panel(self, step: StepRecord) -> None:
		assert self.ax_info is not None
		ax = self.ax_info
		ax.clear()
		ax.axis("off")

		lines = [
			f"Paso {self.current_step_index + 1}/{len(self.steps)}",
			f"Operación: {step.operation}",
			f"Fórmula: {step.formula}",
			"",
			f"Nota: {step.note}",
			"",
			"Matrices involucradas:",
		]

		for name, value in step.matrices.items():
			if isinstance(value, np.ndarray):
				lines.append(f"- {name}: shape={value.shape}")
			else:
				lines.append(f"- {name}: {type(value).__name__}")

		result = step.result
		lines.extend(["", "Resultado numérico:"])
		if isinstance(result, dict):
			for key, value in result.items():
				lines.append(f"- {key}: {value}")
		else:
			lines.append(str(result))

		ax.text(
			0.02,
			0.98,
			"\n".join(lines),
			transform=ax.transAxes,
			va="top",
			ha="left",
			fontsize=11,
			family="monospace",
			bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor="#94a3b8"),
		)
		ax.set_title("Debugger matemático visual", fontsize=13, pad=10)

	def _draw_matrix_panel(self, step: StepRecord) -> None:
		assert self.ax_matrix is not None
		ax = self.ax_matrix
		ax.clear()

		matrix = self._choose_display_matrix(step)
		if matrix is None:
			ax.axis("off")
			ax.text(0.5, 0.5, "No hay matriz para visualizar", ha="center", va="center")
			return

		arr = np.asarray(matrix)
		if arr.ndim == 1:
			arr = arr.reshape(1, -1)

		vmax = float(np.max(np.abs(arr))) if arr.size else 1.0
		vmax = vmax if vmax > 0 else 1.0
		im = ax.imshow(arr, cmap="bwr", aspect="auto", vmin=-vmax, vmax=vmax, interpolation="nearest")
		ax.set_title(f"Vista de matriz: {self._choose_matrix_title(step)}", fontsize=12)
		ax.set_xlabel(f"shape={arr.shape}")
		ax.set_ylabel("índice")
		plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

	def _draw_overview_panel(self, step: StepRecord) -> None:
		assert self.ax_overview is not None
		ax = self.ax_overview
		ax.clear()
		ax.axis("off")

		status = self._current_status_text()
		ax.text(
			0.02,
			0.95,
			status,
			transform=ax.transAxes,
			va="top",
			ha="left",
			fontsize=11,
			bbox=dict(boxstyle="round,pad=0.45", facecolor="#ecfeff", edgecolor="#06b6d4"),
		)

		overview_lines = [
			"Capas del modelo:",
			"- Input Layer",
			"- Hidden Layer",
			"- Output Layer",
			"",
			"Valores destacados:",
		]

		for name, value in step.matrices.items():
			if isinstance(value, np.ndarray):
				stats = matrix_utils.matrix_statistics(value)
				overview_lines.append(f"- {name}: mean={stats['mean']:.4f}, std={stats['std']:.4f}")

		ax.text(
			0.02,
			0.45,
			"\n".join(overview_lines),
			transform=ax.transAxes,
			va="top",
			ha="left",
			fontsize=10,
			family="monospace",
		)
		ax.set_title("Vista general", fontsize=12)

	def _play_frame(self, _frame):
		if not self.is_playing or not self.steps:
			return
		if self.current_step_index < len(self.steps) - 1:
			self.current_step_index += 1
			self._render_current_step()
		else:
			self.pause()

	# ------------------------------------------------------------------
	# Helper utilities
	# ------------------------------------------------------------------
	def _normalize_speed(self, speed: str) -> str:
		value = (speed or "manual").lower()
		if value not in {"manual", "slow", "fast"}:
			raise ValueError("speed must be 'manual', 'slow', or 'fast'")
		return value

	def _set_speed_from_radio(self, label: str) -> None:
		self.speed = self._normalize_speed(label)
		self.interval_ms = {"manual": 900, "slow": 1400, "fast": 350}[self.speed]

	def _get_weights_snapshot(self) -> Dict[str, np.ndarray]:
		if not hasattr(self.network, "get_weights"):
			raise AttributeError("network must provide get_weights()")
		weights = self.network.get_weights()
		return {
			"W_input_hidden": np.asarray(weights["W_input_hidden"]).copy(),
			"b_hidden": np.asarray(weights["b_hidden"]).copy(),
			"W_hidden_output": np.asarray(weights["W_hidden_output"]).copy(),
			"b_output": np.asarray(weights["b_output"]).copy(),
		}

	def _apply_update_to_snapshot(self, weights: Dict[str, np.ndarray], gradients: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
		updated = {
			"W_input_hidden": self.optimizer.update_weights(weights["W_input_hidden"], gradients["dW_input_hidden"]),
			"b_hidden": self.optimizer.update_biases(weights["b_hidden"], gradients["db_hidden"]),
			"W_hidden_output": self.optimizer.update_weights(weights["W_hidden_output"], gradients["dW_hidden_output"]),
			"b_output": self.optimizer.update_biases(weights["b_output"], gradients["db_output"]),
		}
		return updated

	@staticmethod
	def _get_cache_value(cache: Dict[str, Any], *keys):
		for key in keys:
			if key in cache and cache[key] is not None:
				return cache[key]
		return None

	@staticmethod
	def _sample_value(value: Optional[np.ndarray]) -> Optional[float]:
		if value is None:
			return None
		arr = np.asarray(value)
		if arr.size == 0:
			return None
		return float(arr.reshape(-1)[0])

	def _choose_display_matrix(self, step: StepRecord) -> Optional[np.ndarray]:
		priority = [
			"Z1", "A1", "Z2", "A2", "dZ2", "dZ1", "dW2", "dW1",
			"W1_after", "W2_after", "W1_before", "W2_before", "X", "Y",
		]
		for key in priority:
			if key in step.matrices and isinstance(step.matrices[key], np.ndarray):
				return step.matrices[key]
		for value in step.matrices.values():
			if isinstance(value, np.ndarray):
				return value
		return None

	def _choose_matrix_title(self, step: StepRecord) -> str:
		matrix = self._choose_display_matrix(step)
		if matrix is None:
			return step.name
		for key, value in step.matrices.items():
			if value is matrix:
				return key
		return step.name

	def _current_status_text(self) -> str:
		latest_epoch = self._session.get("epoch", None)
		batch_idx = self._session.get("batch_idx", None)
		loss = self._session.get("loss", None)
		accuracy = self._session.get("accuracy", None)

		lines = [
			f"Modo: {self.speed.upper()}",
			f"Paso actual: {self.current_step_index + 1}/{len(self.steps) if self.steps else 0}",
		]
		if latest_epoch is not None:
			lines.append(f"Epoch: {latest_epoch}")
		if batch_idx is not None:
			lines.append(f"Batch: {batch_idx}")
		if loss is not None:
			lines.append(f"Loss: {loss:.6f}")
		if accuracy is not None:
			lines.append(f"Accuracy: {accuracy:.4f}")
		return "\n".join(lines)

	def _update_status(self, epoch: Optional[int] = None, batch_idx: Optional[int] = None, loss: Optional[float] = None, accuracy: Optional[float] = None) -> None:
		if epoch is not None:
			self._session["epoch"] = int(epoch)
		if batch_idx is not None:
			self._session["batch_idx"] = int(batch_idx)
		if loss is not None:
			self._session["loss"] = float(loss)
		if accuracy is not None:
			self._session["accuracy"] = float(accuracy)


if __name__ == "__main__":
	# Small smoke test with a synthetic network is intentionally omitted here
	# because the debugger is meant to be attached to a real trained network.
	print("StepByStepMode module loaded.")
