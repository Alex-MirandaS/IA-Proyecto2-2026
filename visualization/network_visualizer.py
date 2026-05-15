"""
Network visualization for the educational MLP project.

This module is intentionally visual and explanatory rather than algorithmic.
It receives a `NeuralNetwork` instance and turns the current model state into
an academic diagram showing:
- neurons per layer
- weighted connections
- activations and deltas
- forward and backward flow
- training/inference/debug status

The implementation uses NetworkX as the graph model and Matplotlib as the
rendering backend. The visualization is kept modular so it can be called from
training loops, notebooks, or quick inference demos without changing the core
network logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

try:
	import networkx as nx
except ImportError:
	class _FallbackDiGraph:
		def __init__(self):
			self._nodes = {}
			self._edges = []

		def add_node(self, node_id, **attrs):
			self._nodes[node_id] = attrs

		def add_edge(self, source_node, target_node, **attrs):
			self._edges.append((source_node, target_node, attrs))

		@property
		def nodes(self):
			return self._nodes

		def edges(self, data=False):
			if data:
				return list(self._edges)
			return [(source, target) for source, target, _ in self._edges]

	class _FallbackNX:
		DiGraph = _FallbackDiGraph

	nx = _FallbackNX()

try:
	from neural_network.network import NeuralNetwork
except ImportError:
	from network import NeuralNetwork  # type: ignore

try:
	from utils import matrix_utils
	from utils import math_utils
except ImportError:
	import matrix_utils  # type: ignore
	import math_utils  # type: ignore


class NetworkVisualizer:
	"""Draw and refresh the architecture of a small educational MLP.

	The class is designed around the current project structure:
	- `neural_network/network.py` owns the model state
	- `training/trainer.py` updates that state during training
	- this visualizer reads the network state and renders it for education

	The visualizer does not modify the model; it only reads and displays.
	"""

	def __init__(
		self,
		network: NeuralNetwork,
		mode: str = "debug",
		interactive: bool = True,
		figsize: Tuple[int, int] = (18, 10),
		background_color: str = "#0f111a",
		layer_spacing: float = 3.8,
		node_min_size: float = 12.0,
		node_max_size: float = 34.0,
		edge_alpha: float = 0.30,
		show_full_labels: bool = False,
	) -> None:
		if network is None:
			raise ValueError("network is required")

		self.network = network
		self.state = VisualizationState(mode=mode)
		self.interactive = bool(interactive)
		self.figsize = figsize
		self.background_color = background_color
		self.layer_spacing = float(layer_spacing)
		self.node_min_size = float(node_min_size)
		self.node_max_size = float(node_max_size)
		self.edge_alpha = float(edge_alpha)
		self.show_full_labels = bool(show_full_labels)

		self.graph: nx.DiGraph = nx.DiGraph()
		self.positions: Dict[str, Tuple[float, float]] = {}
		self.layer_nodes: Dict[str, list] = {"input": [], "hidden": [], "output": []}

		self.fig, self.ax = plt.subplots(figsize=self.figsize)
		self.fig.patch.set_facecolor(self.background_color)
		self.ax.set_facecolor(self.background_color)

		self._edge_collection = None
		self._node_collections: Dict[str, object] = {}
		self._annotation_artist = None

		if self.interactive:
			plt.ion()

		self._sync_from_network()

	# ------------------------------------------------------------------
	# Public state helpers
	# ------------------------------------------------------------------
	def set_mode(self, mode: str) -> None:
		"""Set the visualization mode: training, inference, or debug."""
		mode_normalized = (mode or "debug").lower()
		if mode_normalized not in {"training", "inference", "debug"}:
			raise ValueError("mode must be 'training', 'inference', or 'debug'")
		self.state.mode = mode_normalized

	def set_training_state(
		self,
		epoch: Optional[int] = None,
		iteration: Optional[int] = None,
		loss: Optional[float] = None,
		accuracy: Optional[float] = None,
	) -> None:
		"""Store the latest training metrics for the overlay panel."""
		self.state.epoch = epoch if epoch is None else int(epoch)
		self.state.iteration = iteration if iteration is None else int(iteration)
		self.state.loss = loss if loss is None else float(loss)
		self.state.accuracy = accuracy if accuracy is None else float(accuracy)

	# ------------------------------------------------------------------
	# Network state extraction
	# ------------------------------------------------------------------
	def _sync_from_network(self) -> None:
		"""Read the current model state from the network object."""
		self.weights_input_hidden = None
		self.weights_hidden_output = None
		self.hidden_activations = None
		self.output_activations = None
		self.hidden_deltas = None
		self.output_deltas = None

		self._extract_weights()
		self._extract_activations()
		self._extract_deltas()

	def _extract_weights(self) -> None:
		"""Retrieve weights from the network using the public API first."""
		weights = {}
		if hasattr(self.network, "get_weights"):
			try:
				weights = self.network.get_weights() or {}
			except Exception:
				weights = {}

		hidden_layer = getattr(self.network, "hidden_layer", None)
		output_layer = getattr(self.network, "output_layer", None)

		self.weights_input_hidden = weights.get(
			"W_input_hidden",
			getattr(hidden_layer, "weights", None),
		)
		self.weights_hidden_output = weights.get(
			"W_hidden_output",
			getattr(output_layer, "weights", None),
		)

		self.bias_hidden = weights.get("b_hidden", getattr(hidden_layer, "biases", None))
		self.bias_output = weights.get("b_output", getattr(output_layer, "biases", None))

	def _extract_activations(self) -> None:
		"""Retrieve activations from the most recent forward pass."""
		forward_module = getattr(self.network, "forward", None)
		forward_cache = getattr(forward_module, "cache", {}) if forward_module is not None else {}

		hidden_layer = getattr(self.network, "hidden_layer", None)
		output_layer = getattr(self.network, "output_layer", None)

		self.hidden_activations = self._first_available(
			forward_cache,
			("a_hidden", "A1", "activations_hidden"),
			fallback=getattr(hidden_layer, "activations", None),
		)
		self.output_activations = self._first_available(
			forward_cache,
			("a_output", "A2", "output_activations"),
			fallback=getattr(output_layer, "activations", None),
		)
		self.input_values = self._first_available(
			forward_cache,
			("X", "x", "input_values"),
			fallback=None,
		)

	def _extract_deltas(self) -> None:
		"""Retrieve deltas from the backpropagation helper."""
		backprop_module = getattr(self.network, "backprop", None)
		deltas = getattr(backprop_module, "deltas", {}) if backprop_module is not None else {}

		hidden_layer = getattr(self.network, "hidden_layer", None)
		output_layer = getattr(self.network, "output_layer", None)

		self.hidden_deltas = self._first_available(
			deltas,
			("dZ1", "hidden_delta", "delta_hidden"),
			fallback=getattr(hidden_layer, "delta", None),
		)
		self.output_deltas = self._first_available(
			deltas,
			("dZ2", "output_delta", "delta_output"),
			fallback=getattr(output_layer, "delta", None),
		)

	@staticmethod
	def _first_available(mapping: Dict, keys: Iterable[str], fallback=None):
		for key in keys:
			if key in mapping and mapping[key] is not None:
				return mapping[key]
		return fallback

	def update_from_network(self, network: Optional[NeuralNetwork] = None) -> None:
		"""Refresh cached visual data from the current neural network."""
		if network is not None:
			self.network = network
		self._sync_from_network()

	# ------------------------------------------------------------------
	# Graph construction helpers
	# ------------------------------------------------------------------
	def _build_graph(self) -> None:
		"""Create a full graph representation of the MLP architecture."""
		self.graph = nx.DiGraph()
		self.positions = {}
		self.layer_nodes = {"input": [], "hidden": [], "output": []}

		self._add_layer_nodes("input", 784, x=0.0)
		self._add_layer_nodes("hidden", 64, x=self.layer_spacing)
		self._add_layer_nodes("output", 10, x=self.layer_spacing * 2)

		self._add_layer_edges("input", "hidden", self.weights_input_hidden)
		self._add_layer_edges("hidden", "output", self.weights_hidden_output)

	def _add_layer_nodes(self, layer_name: str, count: int, x: float) -> None:
		y_positions = np.linspace(count / 2.0, -count / 2.0, count)
		for index, y in enumerate(y_positions):
			node_id = f"{layer_name}_{index}"
			self.graph.add_node(node_id, layer=layer_name, index=index)
			self.layer_nodes[layer_name].append(node_id)
			self.positions[node_id] = (x, float(y))

	def _add_layer_edges(self, source_layer: str, target_layer: str, weights: Optional[np.ndarray]) -> None:
		if weights is None:
			return

		weights = np.asarray(weights)
		if weights.ndim != 2:
			raise ValueError(f"Weights for {source_layer}->{target_layer} must be 2D")

		source_nodes = self.layer_nodes[source_layer]
		target_nodes = self.layer_nodes[target_layer]

		expected_shape = (len(target_nodes), len(source_nodes))
		if weights.shape != expected_shape:
			raise ValueError(
				f"Shape mismatch for {source_layer}->{target_layer}: expected {expected_shape}, got {weights.shape}"
			)

		for target_index, target_node in enumerate(target_nodes):
			for source_index, source_node in enumerate(source_nodes):
				weight = float(weights[target_index, source_index])
				self.graph.add_edge(source_node, target_node, weight=weight)

	# ------------------------------------------------------------------
	# Drawing helpers
	# ------------------------------------------------------------------
	def draw_network(self, show: bool = True):
		"""Draw the full network architecture from scratch.

		This method is the main entry point used by notebooks and demos.
		It renders nodes, connections, annotations, and the current status.
		"""
		self._sync_from_network()
		self._build_graph()

		self.ax.clear()
		self.ax.set_facecolor(self.background_color)
		self.fig.patch.set_facecolor(self.background_color)
		self.ax.axis("off")

		self._draw_connections()
		self._draw_nodes()
		self._draw_layer_labels()
		self._draw_status_panel()

		if self.state.mode in {"training", "debug"}:
			self.highlight_forward_path(ax=self.ax, show=False)

		if self.state.mode == "debug":
			self.show_activations(ax=self.ax, show=False)
			self.show_deltas(ax=self.ax, show=False)
			self.highlight_backpropagation(ax=self.ax, show=False)

		self.ax.set_xlim(-1.3, self.layer_spacing * 2.8)
		self.ax.set_ylim(-420, 420)
		self.fig.tight_layout()

		if show:
			plt.show(block=False)
			if self.interactive:
				plt.pause(0.001)

		return self.fig, self.ax

	def _draw_connections(self) -> None:
		"""Draw weight-dependent connections between layers."""
		segments = []
		widths = []
		colors = []

		for source_node, target_node, data in self.graph.edges(data=True):
			source_pos = self.positions[source_node]
			target_pos = self.positions[target_node]
			segments.append([source_pos, target_pos])

			weight = float(data.get("weight", 0.0))
			widths.append(self._weight_to_linewidth(weight))
			colors.append((0.18, 0.47, 0.95, self.edge_alpha) if weight >= 0 else (0.91, 0.25, 0.25, self.edge_alpha))

		if segments:
			self._edge_collection = LineCollection(segments, colors=colors, linewidths=widths, zorder=1)
			self.ax.add_collection(self._edge_collection)

	def _draw_nodes(self) -> None:
		"""Draw neurons as circular nodes with layer-specific styling."""
		layer_styles = {
			"input": {"facecolor": "#cfd8dc", "edgecolor": "#90a4ae", "size": 16.0},
			"hidden": {"facecolor": "#7dd3fc", "edgecolor": "#38bdf8", "size": 22.0},
			"output": {"facecolor": "#fca5a5", "edgecolor": "#ef4444", "size": 28.0},
		}

		self._node_collections.clear()

		for layer_name, nodes in self.layer_nodes.items():
			xs = [self.positions[node][0] for node in nodes]
			ys = [self.positions[node][1] for node in nodes]
			styles = layer_styles[layer_name]

			sizes = np.full(len(nodes), self._layer_node_size(layer_name, styles["size"]), dtype=float)
			collection = self.ax.scatter(
				xs,
				ys,
				s=sizes,
				c=styles["facecolor"],
				edgecolors=styles["edgecolor"],
				linewidths=0.4,
				zorder=2,
			)
			self._node_collections[layer_name] = collection

		# Highlight a small “summary” axis line to guide the eye through flow.
		self.ax.plot([0.0, self.layer_spacing * 2], [0.0, 0.0], color="#94a3b8", alpha=0.10, linewidth=1.0, zorder=0)

	def _draw_layer_labels(self) -> None:
		"""Label the three layers with counts and educational hints."""
		labels = [
			(0.0, 390, "Entrada\n784 neuronas"),
			(self.layer_spacing, 390, "Oculta\n64 neuronas"),
			(self.layer_spacing * 2, 390, "Salida\n10 neuronas"),
		]
		for x, y, label in labels:
			self.ax.text(
				x,
				y,
				label,
				color="white",
				fontsize=12,
				ha="center",
				va="bottom",
				fontweight="bold",
				zorder=5,
			)

	def _draw_status_panel(self) -> None:
		"""Display epoch, iteration, loss and accuracy in a small overlay."""
		lines = [f"Mode: {self.state.mode.upper()}"]
		if self.state.epoch is not None:
			lines.append(f"Epoch: {self.state.epoch}")
		if self.state.iteration is not None:
			lines.append(f"Iteration: {self.state.iteration}")
		if self.state.loss is not None:
			lines.append(f"Loss: {self.state.loss:.6f}")
		if self.state.accuracy is not None:
			lines.append(f"Accuracy: {self.state.accuracy:.4f}")

		# Educational summary of the current parameter scale.
		if self.weights_input_hidden is not None and self.weights_hidden_output is not None:
			try:
				stats_w1 = matrix_utils.matrix_statistics(np.asarray(self.weights_input_hidden))
				stats_w2 = matrix_utils.matrix_statistics(np.asarray(self.weights_hidden_output))
				lines.append(f"W1 μ/σ: {stats_w1['mean']:.3f}/{stats_w1['std']:.3f}")
				lines.append(f"W2 μ/σ: {stats_w2['mean']:.3f}/{stats_w2['std']:.3f}")
			except Exception:
				pass

		panel_text = "\n".join(lines)
		self.ax.text(
			0.01,
			0.98,
			panel_text,
			transform=self.ax.transAxes,
			va="top",
			ha="left",
			fontsize=11,
			color="white",
			bbox=dict(boxstyle="round,pad=0.5", facecolor="#111827", edgecolor="#334155", alpha=0.95),
			zorder=10,
		)

	def _weight_to_linewidth(self, weight: float) -> float:
		"""Map absolute weight value to a visually useful line width."""
		abs_weight = float(abs(weight))
		scaled = abs_weight * 12.0
		scaled = math_utils.clip_values(np.array([scaled]), 0.15, 3.0)[0]
		return float(scaled)

	def _layer_node_size(self, layer_name: str, base_size: float) -> float:
		"""Scale node size so large layers stay readable."""
		count = len(self.layer_nodes.get(layer_name, [])) or 1
		size = base_size * max(0.5, min(1.5, 20.0 / np.sqrt(count)))
		size = math_utils.clip_values(np.array([size]), self.node_min_size, self.node_max_size)[0]
		return float(size)

	# ------------------------------------------------------------------
	# Visual overlays
	# ------------------------------------------------------------------
	def update_weights_visualization(self):
		"""Redraw the edge layer using the current weights."""
		return self.refresh()

	def highlight_forward_path(self, ax=None, show: bool = True):
		"""Highlight the conceptual forward flow from input to output.

		In a fully connected MLP every neuron contributes, so this method
		emphasizes the layer-to-layer direction rather than a single route.
		"""
		ax = ax or self.ax
		arrows = [
			(0.55, 0.0, self.layer_spacing - 0.55, 0.0),
			(self.layer_spacing + 0.55, 0.0, self.layer_spacing * 2 - 0.55, 0.0),
		]
		for x1, y1, x2, y2 in arrows:
			ax.annotate(
				"",
				xy=(x2, y2),
				xytext=(x1, y1),
				arrowprops=dict(arrowstyle="->", color="#22c55e", lw=2.5, alpha=0.85),
				zorder=6,
			)

		ax.text(
			self.layer_spacing,
			-395,
			"Forward propagation",
			color="#22c55e",
			fontsize=11,
			ha="center",
			va="top",
			fontweight="bold",
			zorder=6,
		)

		if show:
			self._maybe_pause()
		return ax

	def highlight_backpropagation(self, ax=None, show: bool = True):
		"""Highlight the backward flow from output back to input."""
		ax = ax or self.ax
		arrows = [
			(self.layer_spacing * 2 - 0.55, -18, self.layer_spacing + 0.55, -18),
			(self.layer_spacing - 0.55, -18, 0.55, -18),
		]
		for x1, y1, x2, y2 in arrows:
			ax.annotate(
				"",
				xy=(x2, y2),
				xytext=(x1, y1),
				arrowprops=dict(arrowstyle="->", color="#a855f7", lw=2.5, linestyle="--", alpha=0.85),
				zorder=6,
			)

		ax.text(
			self.layer_spacing,
			-365,
			"Backward propagation",
			color="#a855f7",
			fontsize=11,
			ha="center",
			va="top",
			fontweight="bold",
			zorder=6,
		)

		if show:
			self._maybe_pause()
		return ax

	def show_activations(self, ax=None, show: bool = True):
		"""Color nodes using the latest hidden and output activations."""
		ax = ax or self.ax
		if self.hidden_activations is not None:
			self._apply_node_overlay(ax, self.layer_nodes["hidden"], self.hidden_activations, cmap="viridis", label="Hidden activations")
		if self.output_activations is not None:
			self._apply_node_overlay(ax, self.layer_nodes["output"], self.output_activations, cmap="plasma", label="Output activations")

		if show:
			self._maybe_pause()
		return ax

	def show_deltas(self, ax=None, show: bool = True):
		"""Overlay delta magnitudes using a diverging colormap."""
		ax = ax or self.ax
		if self.hidden_deltas is not None:
			self._apply_node_overlay(ax, self.layer_nodes["hidden"], self.hidden_deltas, cmap="seismic", center_zero=True, label="Hidden deltas")
		if self.output_deltas is not None:
			self._apply_node_overlay(ax, self.layer_nodes["output"], self.output_deltas, cmap="seismic", center_zero=True, label="Output deltas")

		if show:
			self._maybe_pause()
		return ax

	def _apply_node_overlay(
		self,
		ax,
		node_ids,
		values,
		cmap: str = "viridis",
		center_zero: bool = False,
		label: str = "",
	) -> None:
		"""Render a color overlay for nodes based on a vector of values."""
		values_arr = self._coerce_vector(values, len(node_ids))
		if values_arr.size == 0:
			return

		if center_zero:
			vmax = float(np.max(np.abs(values_arr))) if values_arr.size else 1.0
			vmin = -vmax
		else:
			vmin = float(np.min(values_arr))
			vmax = float(np.max(values_arr))
			if np.isclose(vmin, vmax):
				vmax = vmin + 1e-6

		norm = Normalize(vmin=vmin, vmax=vmax)
		cmap_obj = plt.get_cmap(cmap)
		colors = cmap_obj(norm(values_arr))

		xs = [self.positions[node][0] for node in node_ids]
		ys = [self.positions[node][1] for node in node_ids]
		ax.scatter(
			xs,
			ys,
			s=[self._layer_node_size(self.graph.nodes[node]["layer"], 24.0) * 1.2 for node in node_ids],
			c=colors,
			edgecolors="white",
			linewidths=0.9,
			alpha=0.65,
			zorder=3,
		)

		if label:
			ax.text(
				self.layer_spacing * 2.55,
				355 if "activation" in label.lower() else 325,
				label,
				color="white",
				fontsize=9,
				ha="right",
				va="center",
				bbox=dict(boxstyle="round,pad=0.2", facecolor="#1f2937", edgecolor="#475569", alpha=0.85),
				zorder=10,
			)

	@staticmethod
	def _coerce_vector(values, expected_size: int) -> np.ndarray:
		"""Convert batch-shaped tensors into a single layer-sized vector."""
		arr = np.asarray(values)

		if arr.ndim == 0:
			return np.array([float(arr)])

		if arr.ndim == 1:
			return arr.reshape(-1)[:expected_size]

		# Common project layout is (neurons, batch_size). Use the first sample.
		if arr.ndim == 2 and arr.shape[0] == expected_size:
			return arr[:, 0].reshape(-1)

		# Sometimes tensors may be transposed. Try the row-first layout too.
		if arr.ndim == 2 and arr.shape[1] == expected_size:
			return arr[0, :].reshape(-1)

		flat = arr.reshape(-1)
		if flat.size >= expected_size:
			return flat[:expected_size]
		return np.resize(flat, expected_size)

	# ------------------------------------------------------------------
	# Public refresh API
	# ------------------------------------------------------------------
	def refresh(
		self,
		network: Optional[NeuralNetwork] = None,
		epoch: Optional[int] = None,
		iteration: Optional[int] = None,
		loss: Optional[float] = None,
		accuracy: Optional[float] = None,
		show: bool = True,
	):
		"""Refresh the entire visualization using the latest model state."""
		if network is not None:
			self.network = network

		if any(value is not None for value in (epoch, iteration, loss, accuracy)):
			self.set_training_state(epoch=epoch, iteration=iteration, loss=loss, accuracy=accuracy)

		self.update_from_network()
		self.draw_network(show=False)

		if show:
			plt.show(block=False)
			if self.interactive:
				plt.pause(0.001)

		return self.fig, self.ax

	def _maybe_pause(self) -> None:
		"""Allow interactive environments to update the current figure."""
		if self.interactive:
			plt.pause(0.001)


if __name__ == "__main__":
	# Lightweight smoke test with a network instance when available.
	try:
		from neural_network.network import NeuralNetwork as _Net
	except Exception:
		_Net = NeuralNetwork  # type: ignore

	demo_network = _Net()
	visualizer = NetworkVisualizer(demo_network, mode="debug", interactive=False)
	visualizer.refresh(show=False)
	print("NetworkVisualizer smoke test completed.")
