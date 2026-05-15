/* =========================================
   REAL-TIME NETWORK VISUALIZATION
========================================= */

(function () {
	"use strict";

	const state = {
		socket: null,
		svg: null,
		nodes: { input: [], hidden: [], output: [] },
		nodeGroups: { input: null, hidden: null, output: null },
		connections: [],
		metrics: {
			activations: null,
			weights: null,
			forwardStep: null,
			backwardStep: null,
		},
		dimensions: {
			width: 0,
			height: 0,
		},
		animationQueue: Promise.resolve(),
		lastRenderAt: 0,
	};

	const CONFIG = {
		maxVisibleInput: 12,
		maxVisibleHidden: 10,
		maxVisibleOutput: 10,
		nodeRadius: 18,
		layerPadding: 70,
		topPadding: 90,
		bottomPadding: 80,
		minStrokeWidth: 0.8,
		maxStrokeWidth: 4.5,
		animationStepMs: 220,
	};

	/* =========================================
	   HELPERS
	========================================= */

	function $(selector) {
		return document.querySelector(selector);
	}

	function clamp(value, min, max) {
		return Math.max(min, Math.min(max, value));
	}

	function toArray(value) {
		if (value === null || value === undefined) return null;
		if (Array.isArray(value)) return value;
		if (typeof value === "object" && Array.isArray(value.data)) return value.data;
		return value;
	}

	function normalizeNumber(value, fallback = 0) {
		const num = Number(value);
		return Number.isFinite(num) ? num : fallback;
	}

	function to1D(values) {
		if (values === null || values === undefined) return [];
		const arr = Array.isArray(values) ? values.flat(Infinity) : [values];
		return arr.map(v => normalizeNumber(v, 0));
	}

	function getSignColor(value, alpha = 0.55) {
		const num = normalizeNumber(value, 0);
		if (num >= 0) return `rgba(14, 165, 233, ${alpha})`;
		return `rgba(249, 115, 22, ${alpha})`;
	}

	function intensityOpacity(value, min = 0.25, max = 1) {
		const magnitude = Math.abs(normalizeNumber(value, 0));
		return clamp(min + magnitude * 0.75, min, max);
	}

	function safeRemove(element) {
		if (element && element.parentNode) element.parentNode.removeChild(element);
	}

	function container() {
		return $("#network-container");
	}

	function ensureContainerStructure() {
		const host = container();
		if (!host) return null;

		host.classList.add("network-container");
		host.style.position = "relative";
		host.style.overflow = "hidden";

		let svg = host.querySelector("svg.network-svg");
		if (!svg) {
			svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
			svg.setAttribute("class", "network-svg");
			svg.setAttribute("role", "img");
			svg.setAttribute("aria-label", "Visualización de la red neuronal");
			svg.style.width = "100%";
			svg.style.height = "620px";
			host.appendChild(svg);
		}

		let overlay = host.querySelector(".network-overlay");
		if (!overlay) {
			overlay = document.createElement("div");
			overlay.className = "network-overlay";
			overlay.style.position = "absolute";
			overlay.style.left = "0";
			overlay.style.top = "0";
			overlay.style.right = "0";
			overlay.style.bottom = "0";
			overlay.style.pointerEvents = "none";
			overlay.style.display = "flex";
			overlay.style.alignItems = "flex-end";
			overlay.style.justifyContent = "space-between";
			overlay.style.padding = "18px";
			host.appendChild(overlay);
		}

		let infoPanel = host.querySelector(".weight-info-panel");
		if (!infoPanel) {
			infoPanel = document.createElement("div");
			infoPanel.className = "weight-info-panel";
			infoPanel.innerHTML = `
				<h3>Estado de la red</h3>
				<div class="weight-row"><span>Modo</span><strong id="viz-mode">idle</strong></div>
				<div class="weight-row"><span>Forward</span><strong id="viz-forward-step">-</strong></div>
				<div class="weight-row"><span>Backward</span><strong id="viz-backward-step">-</strong></div>
				<div class="weight-row"><span>Activaciones</span><strong id="viz-activation-count">0</strong></div>
				<div class="weight-row"><span>Pesos</span><strong id="viz-weight-count">0</strong></div>
			`;
			host.appendChild(infoPanel);
		}

		return svg;
	}

	function updateInfoPanel() {
		const mode = $("#viz-mode");
		const forward = $("#viz-forward-step");
		const backward = $("#viz-backward-step");
		const activationCount = $("#viz-activation-count");
		const weightCount = $("#viz-weight-count");

		if (mode) mode.textContent = state.metrics.backwardStep ? "backprop" : (state.metrics.forwardStep ? "forward" : "idle");
		if (forward) forward.textContent = state.metrics.forwardStep?.name || state.metrics.forwardStep?.operation || "-";
		if (backward) backward.textContent = state.metrics.backwardStep?.name || state.metrics.backwardStep?.operation || "-";

		const activationTotal = (() => {
			const a = state.metrics.activations;
			if (!a) return 0;
			const hidden = to1D(a.hidden).length;
			const output = to1D(a.output).length;
			const input = to1D(a.input).length;
			return input + hidden + output;
		})();

		const weightTotal = (() => {
			const w = state.metrics.weights;
			if (!w) return 0;
			const ih = w.W_input_hidden?.flat ? w.W_input_hidden.flat(Infinity).length : to1D(w.W_input_hidden).length;
			const ho = w.W_hidden_output?.flat ? w.W_hidden_output.flat(Infinity).length : to1D(w.W_hidden_output).length;
			return ih + ho;
		})();

		if (activationCount) activationCount.textContent = String(activationTotal);
		if (weightCount) weightCount.textContent = String(weightTotal);
	}

	function clearSvg() {
		const svg = state.svg || ensureContainerStructure();
		if (!svg) return null;

		while (svg.firstChild) {
			svg.removeChild(svg.firstChild);
		}

		return svg;
	}

	function createSvgEl(tag, attrs = {}) {
		const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
		Object.entries(attrs).forEach(([key, value]) => {
			el.setAttribute(key, String(value));
		});
		return el;
	}

	function sampledCountsFromWeights(weights) {
		const ih = weights?.W_input_hidden;
		const ho = weights?.W_hidden_output;

		const input = Array.isArray(ih) && ih.length ? Math.min(CONFIG.maxVisibleInput, ih[0]?.length || CONFIG.maxVisibleInput) : CONFIG.maxVisibleInput;
		const hidden = Array.isArray(ih) && ih.length ? Math.min(CONFIG.maxVisibleHidden, ih.length) : CONFIG.maxVisibleHidden;
		const output = Array.isArray(ho) && ho.length ? Math.min(CONFIG.maxVisibleOutput, ho.length) : CONFIG.maxVisibleOutput;

		return {
			input: clamp(input, 3, CONFIG.maxVisibleInput),
			hidden: clamp(hidden, 3, CONFIG.maxVisibleHidden),
			output: clamp(output, 3, CONFIG.maxVisibleOutput),
		};
	}

	function computeLayout(counts) {
		const svg = state.svg || ensureContainerStructure();
		if (!svg) return null;

		const rect = svg.getBoundingClientRect();
		const width = Math.max(860, rect.width || 860);
		const height = Math.max(560, rect.height || 560);

		state.dimensions.width = width;
		state.dimensions.height = height;

		const usableHeight = height - CONFIG.topPadding - CONFIG.bottomPadding;
		const layers = ["input", "hidden", "output"];
		const xPositions = {
			input: width * 0.16,
			hidden: width * 0.50,
			output: width * 0.84,
		};

		const positions = {};
		layers.forEach(layer => {
			const count = counts[layer];
			const spacing = usableHeight / Math.max(count - 1, 1);
			positions[layer] = [];

			for (let i = 0; i < count; i++) {
				const y = CONFIG.topPadding + (count === 1 ? usableHeight / 2 : i * spacing);
				positions[layer].push({ x: xPositions[layer], y });
			}
		});

		return positions;
	}

	function layerLabel(layer) {
		return layer === "input" ? "Entrada" : layer === "hidden" ? "Oculta" : "Salida";
	}

	function drawLayerTitle(svg, layer, x, y) {
		const title = createSvgEl("text", {
			x,
			y,
			class: "layer-title",
			fill: "#e2e8f0",
			"font-size": 14,
			"font-weight": 700,
			"text-anchor": "middle",
		});
		title.textContent = `${layerLabel(layer)} layer`;
		svg.appendChild(title);
	}

	function drawNode(svg, layer, index, position, activation = 0) {
		const group = createSvgEl("g", {
			class: `neuron ${layer}-neuron`,
			"data-layer": layer,
			"data-index": index,
			transform: `translate(${position.x}, ${position.y})`,
		});

		const level = clamp(Math.abs(normalizeNumber(activation, 0)), 0, 1);
		const baseColor = layer === "input" ? "#0ea5e9" : layer === "hidden" ? "#f97316" : "#10b981";
		const fill = activation === null || activation === undefined
			? baseColor
			: `rgba(${layer === "input" ? "14,165,233" : layer === "hidden" ? "249,115,22" : "16,185,129"}, ${0.30 + level * 0.70})`;

		const circle = createSvgEl("circle", {
			r: CONFIG.nodeRadius,
			fill,
			stroke: "rgba(255,255,255,0.80)",
			"stroke-width": 2,
		});

		const label = createSvgEl("text", {
			y: 4,
			fill: "white",
			"font-size": 11,
			"font-weight": 700,
			"text-anchor": "middle",
		});
		label.textContent = String(index + 1);

		group.appendChild(circle);
		group.appendChild(label);
		svg.appendChild(group);

		return { group, circle, label };
	}

	function weightAt(matrix, i, j) {
		if (!Array.isArray(matrix) || !matrix.length) return 0;
		const row = matrix[i] || matrix[0] || [];
		if (Array.isArray(row)) {
			if (row[j] !== undefined) return normalizeNumber(row[j], 0);
			const idx = clamp(j, 0, row.length - 1);
			return normalizeNumber(row[idx], 0);
		}
		return normalizeNumber(row, 0);
	}

	function drawConnections(svg, positions, weights) {
		const connections = [];
		const ih = weights?.W_input_hidden;
		const ho = weights?.W_hidden_output;

		const inputPositions = positions.input || [];
		const hiddenPositions = positions.hidden || [];
		const outputPositions = positions.output || [];

		const ihRows = Array.isArray(ih) ? ih.length : 0;
		const ihCols = ihRows && Array.isArray(ih[0]) ? ih[0].length : 0;
		const hoRows = Array.isArray(ho) ? ho.length : 0;
		const hoCols = hoRows && Array.isArray(ho[0]) ? ho[0].length : 0;

		function connectLayer(sourceLayer, targetLayer, matrix, rows, cols) {
			const source = sourceLayer === "input" ? inputPositions : hiddenPositions;
			const target = targetLayer === "hidden" ? hiddenPositions : outputPositions;
			const rowCount = target.length;
			const colCount = source.length;

			for (let t = 0; t < rowCount; t++) {
				for (let s = 0; s < colCount; s++) {
					const actualWeight = rows && cols ? weightAt(matrix, Math.floor(t * Math.max(rows - 1, 1) / Math.max(rowCount - 1, 1)), Math.floor(s * Math.max(cols - 1, 1) / Math.max(colCount - 1, 1))) : 0;
					const thickness = clamp(Math.abs(actualWeight) * 2.5, CONFIG.minStrokeWidth, CONFIG.maxStrokeWidth);
					const line = createSvgEl("line", {
						x1: source[s].x + CONFIG.nodeRadius,
						y1: source[s].y,
						x2: target[t].x - CONFIG.nodeRadius,
						y2: target[t].y,
						class: `connection ${actualWeight >= 0 ? "positive" : "negative"}`,
						stroke: getSignColor(actualWeight, 0.35),
						"stroke-width": thickness,
						"stroke-linecap": "round",
						opacity: intensityOpacity(actualWeight, 0.14, 0.90),
					});

					svg.insertBefore(line, svg.firstChild);
					connections.push({ line, weight: actualWeight, sourceLayer, targetLayer, sourceIndex: s, targetIndex: t });
				}
			}
		}

		if (inputPositions.length && hiddenPositions.length) {
			connectLayer("input", "hidden", ih, ihRows, ihCols);
		}
		if (hiddenPositions.length && outputPositions.length) {
			connectLayer("hidden", "output", ho, hoRows, hoCols);
		}

		state.connections = connections;
		return connections;
	}

	function highlightPath(svg, pathPoints, color, label) {
		if (!pathPoints || !pathPoints.length) return;

		for (let i = 0; i < pathPoints.length - 1; i++) {
			const from = pathPoints[i];
			const to = pathPoints[i + 1];
			const line = createSvgEl("line", {
				x1: from.x,
				y1: from.y,
				x2: to.x,
				y2: to.y,
				stroke: color,
				"stroke-width": 5,
				"stroke-linecap": "round",
				opacity: 0.80,
				class: "signal-flow",
			});
			svg.appendChild(line);
		}

		if (label) {
			const text = createSvgEl("text", {
				x: pathPoints[Math.floor(pathPoints.length / 2)].x,
				y: Math.max(...pathPoints.map(p => p.y)) + 26,
				fill: color,
				"font-size": 12,
				"font-weight": 700,
				"text-anchor": "middle",
			});
			text.textContent = label;
			svg.appendChild(text);
		}
	}

	function drawLegend(svg) {
		const legend = createSvgEl("g", { transform: `translate(22, ${state.dimensions.height - 28})` });

		const items = [
			{ label: "Entrada", color: "#0ea5e9" },
			{ label: "Oculta", color: "#f97316" },
			{ label: "Salida", color: "#10b981" },
			{ label: "Pesos +", color: "#0ea5e9" },
			{ label: "Pesos -", color: "#f97316" },
		];

		let x = 0;
		items.forEach(item => {
			const group = createSvgEl("g", { transform: `translate(${x}, 0)` });
			const dot = createSvgEl("circle", { cx: 8, cy: -6, r: 5, fill: item.color });
			const text = createSvgEl("text", { x: 18, y: -2, fill: "#e2e8f0", "font-size": 11 });
			text.textContent = item.label;
			group.appendChild(dot);
			group.appendChild(text);
			legend.appendChild(group);
			x += 90;
		});

		svg.appendChild(legend);
	}

	/* =========================================
	   CORE DRAWING
	========================================= */

	function drawNetwork() {
		const svg = clearSvg();
		if (!svg) return null;

		state.svg = svg;
		svg.innerHTML = "";

		const weights = state.metrics.weights || {};
		const counts = sampledCountsFromWeights(weights);
		const positions = computeLayout(counts);
		if (!positions) return null;

		drawLayerTitle(svg, "input", positions.input[0].x, 36);
		drawLayerTitle(svg, "hidden", positions.hidden[0].x, 36);
		drawLayerTitle(svg, "output", positions.output[0].x, 36);

		// Conexiones de fondo: su grosor y color representan el peso.
		drawConnections(svg, positions, weights);

		state.nodes = { input: [], hidden: [], output: [] };
		["input", "hidden", "output"].forEach(layer => {
			const group = createSvgEl("g", { class: `${layer}-group` });
			svg.appendChild(group);
			state.nodeGroups[layer] = group;

			positions[layer].forEach((pos, index) => {
				const activationSet = state.metrics.activations?.[layer];
				const activationValue = to1D(activationSet)[index] ?? 0;
				const node = drawNode(group, layer, index, pos, activationValue);
				state.nodes[layer].push(node);
			});
		});

		drawLegend(svg);
		updateNeuronColors(state.metrics.activations);
		updateWeights(state.metrics.weights);
		updateInfoPanel();

		return svg;
	}

	function updateNeuronColors(activations) {
		if (!activations) return;

		const layers = ["input", "hidden", "output"];
		layers.forEach(layer => {
			const values = to1D(activations[layer]);
			const nodes = state.nodes[layer] || [];

			nodes.forEach((node, index) => {
				const value = normalizeNumber(values[index] ?? values[values.length - 1] ?? 0, 0);
				const alpha = clamp(0.25 + Math.abs(value) * 0.75, 0.20, 1);
				const color = layer === "input" ? `rgba(14,165,233,${alpha})` : layer === "hidden" ? `rgba(249,115,22,${alpha})` : `rgba(16,185,129,${alpha})`;
				node.circle.setAttribute("fill", color);
				node.circle.setAttribute("stroke", value >= 0 ? "rgba(255,255,255,0.90)" : "rgba(255,255,255,0.55)");
			});
		});
	}

	function renderWeightMatrix(containerElement, matrix, title) {
		if (!containerElement) return;

		containerElement.innerHTML = "";

		const wrapper = document.createElement("div");
		wrapper.style.display = "flex";
		wrapper.style.flexDirection = "column";
		wrapper.style.gap = "10px";

		const heading = document.createElement("div");
		heading.style.fontWeight = "700";
		heading.style.color = "#0f4c5c";
		heading.textContent = title;

		const matrixEl = document.createElement("div");
		matrixEl.style.display = "grid";
		matrixEl.style.gridTemplateColumns = "repeat(auto-fit, minmax(16px, 1fr))";
		matrixEl.style.gap = "4px";
		matrixEl.style.alignItems = "stretch";

		const rows = Array.isArray(matrix) ? matrix : [];
		const flattened = rows.flat ? rows.flat(Infinity) : to1D(rows);
		const preview = flattened.slice(0, 36);

		preview.forEach(value => {
			const cell = document.createElement("div");
			const num = normalizeNumber(value, 0);
			cell.style.height = "16px";
			cell.style.borderRadius = "4px";
			cell.style.background = getSignColor(num, clamp(0.20 + Math.abs(num) * 0.65, 0.20, 0.95));
			cell.title = String(num.toFixed ? num.toFixed(4) : num);
			matrixEl.appendChild(cell);
		});

		if (!preview.length) {
			const empty = document.createElement("div");
			empty.textContent = "Sin datos";
			empty.style.color = "#7b8a8b";
			matrixEl.appendChild(empty);
		}

		wrapper.appendChild(heading);
		wrapper.appendChild(matrixEl);
		containerElement.appendChild(wrapper);
	}

	function updateWeights(weights) {
		state.metrics.weights = weights || state.metrics.weights;

		const boxes = document.querySelectorAll(".weight-box");
		const inputBox = boxes[0] || null;
		const hiddenBox = boxes[1] || null;
		const neutralBox = boxes[2] || null;

		if (inputBox) renderWeightMatrix(inputBox, weights?.W_input_hidden, "W input → hidden");
		if (hiddenBox) renderWeightMatrix(hiddenBox, weights?.W_hidden_output, "W hidden → output");
		if (neutralBox) renderWeightMatrix(neutralBox, weights?.b_hidden || weights?.b_output || [], "Biases");

		// Redibujar conexiones para reflejar el grosor y color actualizados.
		if (state.svg) {
			drawNetwork();
		}
	}

	function animateForwardPass(stepData) {
		const svg = state.svg || ensureContainerStructure();
		if (!svg || !stepData) return Promise.resolve();

		const step = stepData.step || stepData;
		const matrices = step.matrices || {};
		const activations = {
			input: matrices.X || matrices.input_values || step.input_values,
			hidden: matrices.A1 || matrices.a_hidden || step.hidden_activations,
			output: matrices.A2 || matrices.a_output || step.output_values,
		};

		updateNeuronColors(activations);

		const pathPoints = [];
		["input", "hidden", "output"].forEach(layer => {
			const nodes = state.nodes[layer] || [];
			if (nodes.length) pathPoints.push({ x: nodes[0].circle.parentNode.getAttribute("transform") ? nodes[0].circle.parentNode : null });
		});

		return new Promise(resolve => {
			state.animationQueue = state.animationQueue.then(() => {
				const forwardTag = document.createElement("div");
				forwardTag.className = "network-legend";
				forwardTag.style.position = "absolute";
				forwardTag.style.left = "22px";
				forwardTag.style.top = "18px";
				forwardTag.style.color = "#22c55e";
				forwardTag.style.fontWeight = "700";
				forwardTag.textContent = step.name || step.operation || "Forward propagation";
				const host = container();
				if (host) {
					const old = host.querySelector(".forward-badge");
					safeRemove(old);
					forwardTag.classList.add("forward-badge");
					host.appendChild(forwardTag);
				}

				highlightPath(svg, [
					{ x: state.nodes.input[0]?.circle.parentNode.getAttribute("transform") ? state.nodes.input[0].circle.parentNode : null }
				].filter(Boolean), "#22c55e", "forward");

				setTimeout(() => resolve(stepData), CONFIG.animationStepMs);
			});
		});
	}

	function animateBackpropagation(stepData) {
		const svg = state.svg || ensureContainerStructure();
		if (!svg || !stepData) return Promise.resolve();

		const step = stepData.step || stepData;
		const matrices = step.matrices || {};
		const gradients = {
			hidden: matrices.dZ1 || step.delta_hidden,
			output: matrices.dZ2 || step.delta_output,
		};

		updateNeuronColors({
			hidden: gradients.hidden,
			output: gradients.output,
		});

		return new Promise(resolve => {
			state.animationQueue = state.animationQueue.then(() => {
				const backTag = document.createElement("div");
				backTag.className = "network-legend";
				backTag.style.position = "absolute";
				backTag.style.right = "22px";
				backTag.style.top = "18px";
				backTag.style.color = "#a855f7";
				backTag.style.fontWeight = "700";
				backTag.textContent = step.name || step.operation || "Backpropagation";
				const host = container();
				if (host) {
					const old = host.querySelector(".backward-badge");
					safeRemove(old);
					backTag.classList.add("backward-badge");
					host.appendChild(backTag);
				}

				setTimeout(() => resolve(stepData), CONFIG.animationStepMs);
			});
		});
	}

	function updateActivations(payload) {
		const activations = payload?.activations || payload || {};
		state.metrics.activations = activations;
		updateNeuronColors(activations);
		updateInfoPanel();
	}

	function animateStep(payload) {
		if (!payload) return Promise.resolve();

		const step = payload.step || payload;
		const op = String(step.operation || step.name || "").toLowerCase();
		if (op.includes("back") || op.includes("gradient") || op.includes("delta") || payload.source === "backward") {
			return animateBackpropagation(payload);
		}
		return animateForwardPass(payload);
	}

	/* =========================================
	   SOCKET.IO
	========================================= */

	function initSocket() {
		if (typeof window.io !== "function") return null;

		const socket = window.io({ transports: ["websocket", "polling"] });

		socket.on("connect", () => {
			const host = container();
			if (host) host.setAttribute("data-socket", "connected");
		});

		socket.on("disconnect", () => {
			const host = container();
			if (host) host.setAttribute("data-socket", "disconnected");
		});

		socket.on("activations_update", updateActivations);
		socket.on("activations", updateActivations);
		socket.on("weights_update", (payload) => updateWeights(payload?.weights || payload));
		socket.on("weights", (payload) => updateWeights(payload?.weights || payload));
		socket.on("forward_step", (payload) => {
			state.metrics.forwardStep = payload?.step || payload;
			updateInfoPanel();
			animateForwardPass(payload);
		});
		socket.on("backward_step", (payload) => {
			state.metrics.backwardStep = payload?.step || payload;
			updateInfoPanel();
			animateBackpropagation(payload);
		});

		// Compatibilidad con realtime.py cuando emite debug_step.
		socket.on("debug_step", (payload) => {
			const name = String(payload?.step_name || payload?.step || "").toLowerCase();
			if (name.includes("back") || name.includes("gradient") || name.includes("delta")) {
				socket.emit("backward_step", payload);
				animateBackpropagation(payload);
			} else {
				socket.emit("forward_step", payload);
				animateForwardPass(payload);
			}
		});

		return socket;
	}

	/* =========================================
	   PUBLIC API
	========================================= */

	function normalizePayload(payload) {
		if (!payload) return null;
		if (payload.data && !payload.weights && !payload.activations && !payload.step) return payload.data;
		return payload;
	}

	function drawConnectionsPublic(data) {
		state.metrics.weights = normalizePayload(data)?.weights || data || state.metrics.weights;
		if (state.svg) drawNetwork();
	}

	function updateWeightsPublic(data) {
		updateWeights(normalizePayload(data)?.weights || data);
	}

	function updateActivationsPublic(data) {
		updateActivations(normalizePayload(data));
	}

	function animateForwardPassPublic(data) {
		return animateForwardPass(normalizePayload(data));
	}

	function animateBackpropagationPublic(data) {
		return animateBackpropagation(normalizePayload(data));
	}

	function renderWeightMatrixPublic(containerElement, matrix, title) {
		return renderWeightMatrix(containerElement, matrix, title);
	}

	function mount() {
		const svg = ensureContainerStructure();
		if (!svg) return;

		state.svg = svg;
		state.socket = initSocket();
		drawNetwork();
		updateInfoPanel();

		// Intentar sincronización con el backend si el usuario refresca la vista.
		fetchInitialVisualizationState();
	}

	async function fetchInitialVisualizationState() {
		const paths = [
			"/visualization/network",
			"/api/visualization/network",
			"/visualization/weights",
			"/api/visualization/weights",
			"/visualization/activations",
			"/api/visualization/activations",
			"/visualization/step",
			"/api/visualization/step",
		];

		for (const path of paths) {
			try {
				const res = await fetch(path, { credentials: "same-origin" });
				if (!res.ok) continue;
				const data = await res.json();
				const payload = normalizePayload(data);
				if (!payload) continue;

				if (payload.layers || payload.nodes || payload.weights) {
					state.metrics.weights = payload.weights || state.metrics.weights;
					drawNetwork();
				}

				if (payload.activations) updateActivations(payload);
				if (payload.step) {
					if (String(payload.step.operation || payload.step.name || "").toLowerCase().includes("back")) {
						state.metrics.backwardStep = payload.step;
					} else {
						state.metrics.forwardStep = payload.step;
					}
					updateInfoPanel();
				}
			} catch (error) {
				// Se ignora y se continúa con el siguiente endpoint.
			}
		}
	}

	function exposeGlobals() {
		window.drawNetwork = drawNetwork;
		window.drawConnections = drawConnectionsPublic;
		window.updateWeights = updateWeightsPublic;
		window.updateActivations = updateActivationsPublic;
		window.animateForwardPass = animateForwardPassPublic;
		window.animateBackpropagation = animateBackpropagationPublic;
		window.updateNeuronColors = updateNeuronColors;
		window.renderWeightMatrix = renderWeightMatrixPublic;
	}

	document.addEventListener("DOMContentLoaded", () => {
		exposeGlobals();
		mount();
	});

})();
