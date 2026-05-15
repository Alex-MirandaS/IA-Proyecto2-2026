/* =========================================
   STEP-BY-STEP EDUCATIONAL MODE
========================================= */

(function () {
	"use strict";

	const state = {
		socket: null,
		isPlaying: false,
		isConnected: false,
		currentStepIndex: 0,
		totalSteps: 0,
		currentStep: null,
		history: [],
		autoplayTimer: null,
		animationLock: false,
		endpoints: [
			"/visualization/step",
			"/api/visualization/step",
			"/debug/step-by-step",
			"/api/debug/step-by-step",
		],
	};

	/* =========================================
	   DOM HELPERS
	========================================= */

	function $(selector) {
		return document.querySelector(selector);
	}

	function $id(id) {
		return document.getElementById(id);
	}

	function toPlainText(value) {
		if (value === null || value === undefined) return "-";
		if (typeof value === "string") return value;
		if (typeof value === "number") return Number.isFinite(value) ? value.toString() : "-";
		try {
			return JSON.stringify(value, null, 2);
		} catch (error) {
			return String(value);
		}
	}

	function normalizePayload(payload) {
		if (!payload) return null;
		if (payload.success && payload.data) return payload.data;
		return payload;
	}

	function ensureMathPanel() {
		let panel = $id("math-step-panel");
		if (panel) return panel;

		const container = document.querySelector(".matrix-section") || document.querySelector(".debug-grid") || document.body;
		panel = document.createElement("div");
		panel.id = "math-step-panel";
		panel.className = "card";
		panel.style.marginTop = "20px";
		panel.style.background = "#0f172a";
		panel.style.color = "#e2e8f0";
		panel.style.border = "1px solid rgba(255,255,255,0.08)";
		panel.innerHTML = `
			<div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:12px;">
				<h2 style="margin:0;color:#0ea5e9;">Paso matemático</h2>
				<span id="step-counter" style="font-weight:700;color:#f8fafc;">0 / 0</span>
			</div>
			<div id="step-formula" style="font-size:18px;font-weight:700;margin-bottom:12px;color:#f59e0b;">Esperando pasos...</div>
			<pre id="step-summary" style="white-space:pre-wrap;line-height:1.55;font-size:14px;margin:0;background:rgba(15,23,42,0.65);padding:14px;border-radius:14px;overflow:auto;max-height:260px;">Sin datos.</pre>
		`;

		container.appendChild(panel);
		return panel;
	}

	function ensureStatusToast() {
		let toast = $id("step-mode-status");
		if (toast) return toast;

		const header = document.querySelector(".page-header");
		if (!header) return null;

		toast = document.createElement("div");
		toast.id = "step-mode-status";
		toast.style.marginTop = "12px";
		toast.style.padding = "10px 14px";
		toast.style.borderRadius = "12px";
		toast.style.display = "none";
		toast.style.fontWeight = "600";
		header.appendChild(toast);
		return toast;
	}

	function showStatus(message, type = "info") {
		const toast = ensureStatusToast();
		if (!toast) return;

		const palette = {
			success: { bg: "#ecfdf5", text: "#065f46", border: "#10b981" },
			info: { bg: "#eff6ff", text: "#1e40af", border: "#3b82f6" },
			warning: { bg: "#fffbeb", text: "#92400e", border: "#f59e0b" },
			error: { bg: "#fef2f2", text: "#991b1b", border: "#ef4444" },
		};

		const theme = palette[type] || palette.info;
		toast.textContent = message;
		toast.style.display = "block";
		toast.style.background = theme.bg;
		toast.style.color = theme.text;
		toast.style.border = `1px solid ${theme.border}`;
	}

	function hideStatus() {
		const toast = $id("step-mode-status");
		if (toast) toast.style.display = "none";
	}

	function appendControlButtons() {
		const controls = document.querySelector(".debug-controls");
		if (!controls) return;

		if (!$id("play-step-btn")) {
			const playBtn = document.createElement("button");
			playBtn.id = "play-step-btn";
			playBtn.className = "btn-secondary";
			playBtn.textContent = "Reproducir";
			controls.appendChild(playBtn);
		}

		if (!$id("pause-step-btn")) {
			const pauseBtn = document.createElement("button");
			pauseBtn.id = "pause-step-btn";
			pauseBtn.className = "btn-secondary";
			pauseBtn.textContent = "Pausar";
			controls.appendChild(pauseBtn);
		}
	}

	function setButtonsState() {
		const nextBtn = $id("next-step-btn");
		const prevBtn = $id("previous-step-btn");
		const playBtn = $id("play-step-btn");
		const pauseBtn = $id("pause-step-btn");

		if (nextBtn) nextBtn.disabled = state.isPlaying;
		if (prevBtn) prevBtn.disabled = state.isPlaying;
		if (playBtn) playBtn.disabled = state.isPlaying;
		if (pauseBtn) pauseBtn.disabled = !state.isPlaying;

		if (pauseBtn) pauseBtn.textContent = state.isPlaying ? "Pausar" : "Pausado";
	}

	function getCurrentForwardText() {
		return $id("forward-debug");
	}

	function getCurrentBackpropText() {
		return $id("backprop-debug");
	}

	function getMatrixTable() {
		return document.querySelector(".matrix-table");
	}

	/* =========================================
	   RENDERING
	========================================= */

	function updateMathPanel(stepData) {
		const panel = ensureMathPanel();
		if (!panel) return;

		const step = stepData?.step || stepData || state.currentStep;
		const formulaEl = $id("step-formula");
		const summaryEl = $id("step-summary");
		const counterEl = $id("step-counter");

		if (!step) {
			if (formulaEl) formulaEl.textContent = "Esperando paso...";
			if (summaryEl) summaryEl.textContent = "Sin información matemática disponible.";
			if (counterEl) counterEl.textContent = `${state.currentStepIndex + 1} / ${state.totalSteps || 0}`;
			return;
		}

		const matrices = step.matrices || {};
		const result = step.result || {};
		const operation = step.operation || step.name || "Paso educativo";
		const formula = step.formula || step.equation || step.expression || "";

		if (formulaEl) {
			formulaEl.textContent = formula || operation;
		}

		if (summaryEl) {
			const lines = [];
			lines.push(`Paso: ${operation}`);
			if (step.note) lines.push(`Nota: ${step.note}`);
			if (step.operation) lines.push(`Operación: ${step.operation}`);
			if (step.formula) lines.push(`Fórmula: ${step.formula}`);
			lines.push("");
			lines.push("Entrada / activaciones / gradientes:");

			Object.entries(matrices).forEach(([key, value]) => {
				lines.push(`- ${key}: ${toPlainText(value)}`);
			});

			lines.push("");
			lines.push("Resultado:");
			lines.push(toPlainText(result));

			summaryEl.textContent = lines.join("\n");
		}

		if (counterEl) {
			counterEl.textContent = `${(state.currentStepIndex || 0) + 1} / ${state.totalSteps || 0}`;
		}

		// Sincronización con visualization.js: resaltamos activaciones y pesos si el módulo está cargado.
		highlightActiveConnections(stepData);
		renderCurrentStep(stepData);
	}

	function renderCurrentStep(stepData) {
		const step = stepData?.step || stepData || state.currentStep;
		if (!step) return;

		state.currentStep = step;
		state.totalSteps = stepData?.total_steps ?? state.totalSteps;
		state.currentStepIndex = stepData?.current_step_index ?? state.currentStepIndex;

		const forwardEl = getCurrentForwardText();
		const backpropEl = getCurrentBackpropText();
		const matrices = step.matrices || {};
		const op = String(step.operation || step.name || "").toLowerCase();

		if (forwardEl && (!op.includes("back") && !op.includes("gradient") && !op.includes("delta"))) {
			forwardEl.textContent = toPlainText({
				name: step.name,
				operation: step.operation,
				formula: step.formula,
				matrices,
				result: step.result,
			});
		}

		if (backpropEl && (op.includes("back") || op.includes("gradient") || op.includes("delta"))) {
			backpropEl.textContent = toPlainText({
				name: step.name,
				operation: step.operation,
				formula: step.formula,
				matrices,
				result: step.result,
			});
		}

		const matrixTable = getMatrixTable();
		if (matrixTable && Object.keys(matrices).length) {
			matrixTable.innerHTML = "";
			const rows = Object.entries(matrices).slice(0, 6);

			rows.forEach(([key, value]) => {
				const tr = document.createElement("tr");
				const tdKey = document.createElement("td");
				tdKey.textContent = key;
				tdKey.style.fontWeight = "700";
				tdKey.style.padding = "6px 10px";

				const tdValue = document.createElement("td");
				tdValue.textContent = toPlainText(value).slice(0, 180);
				tdValue.style.padding = "6px 10px";

				tr.appendChild(tdKey);
				tr.appendChild(tdValue);
				matrixTable.appendChild(tr);
			});
		}

		if (window.updateActivations && (matrices.a_hidden || matrices.A1 || matrices.a_output || matrices.A2 || matrices.X)) {
			window.updateActivations({
				activations: {
					input: matrices.X || step.input_values,
					hidden: matrices.a_hidden || matrices.A1 || step.hidden_activations,
					output: matrices.a_output || matrices.A2 || step.output_values,
				},
			});
		}

		if (window.updateWeights && (matrices.W1 || matrices.W2 || matrices.W_input_hidden || matrices.W_hidden_output)) {
			window.updateWeights({
				weights: {
					W_input_hidden: matrices.W_input_hidden || matrices.W1 || null,
					W_hidden_output: matrices.W_hidden_output || matrices.W2 || null,
					b_hidden: matrices.b_hidden || null,
					b_output: matrices.b_output || null,
				},
			});
		}

		if (window.updateNeuronColors) {
			window.updateNeuronColors({
				input: matrices.X || step.input_values,
				hidden: matrices.a_hidden || matrices.A1 || step.hidden_activations,
				output: matrices.a_output || matrices.A2 || step.output_values,
			});
		}

		if (stepData?.source === "backward" || op.includes("back") || op.includes("gradient") || op.includes("delta")) {
			highlightActiveConnections({ direction: "backward", step });
		} else {
			highlightActiveConnections({ direction: "forward", step });
		}
	}

	function highlightActiveConnections(stepData) {
		const step = stepData?.step || stepData || state.currentStep;
		const direction = stepData?.direction || (String(step?.operation || step?.name || "").toLowerCase().includes("back") ? "backward" : "forward");

		const host = document.querySelector("#network-container") || document.body;
		host.querySelectorAll(".step-highlight-overlay").forEach(node => node.remove());

		const overlay = document.createElement("div");
		overlay.className = "step-highlight-overlay";
		overlay.style.position = "absolute";
		overlay.style.left = "0";
		overlay.style.top = "0";
		overlay.style.right = "0";
		overlay.style.bottom = "0";
		overlay.style.pointerEvents = "none";

		const badge = document.createElement("div");
		badge.style.position = "absolute";
		badge.style.left = "18px";
		badge.style.top = "18px";
		badge.style.padding = "8px 12px";
		badge.style.borderRadius = "999px";
		badge.style.fontWeight = "700";
		badge.style.color = "white";
		badge.style.background = direction === "backward" ? "rgba(168,85,247,0.88)" : "rgba(34,197,94,0.88)";
		badge.textContent = direction === "backward" ? "Backpropagation activo" : "Forward propagation activo";

		const snippet = document.createElement("div");
		snippet.style.position = "absolute";
		snippet.style.right = "18px";
		snippet.style.bottom = "18px";
		snippet.style.padding = "10px 14px";
		snippet.style.maxWidth = "360px";
		snippet.style.borderRadius = "14px";
		snippet.style.background = "rgba(15,23,42,0.82)";
		snippet.style.color = "#e2e8f0";
		snippet.style.fontSize = "13px";
		snippet.textContent = step?.formula || step?.operation || "Paso educativo";

		overlay.appendChild(badge);
		overlay.appendChild(snippet);
		host.appendChild(overlay);

		if (window.animateForwardPass && direction === "forward") {
			window.animateForwardPass(stepData);
		}
		if (window.animateBackpropagation && direction === "backward") {
			window.animateBackpropagation(stepData);
		}
	}

	/* =========================================
	   DATA FETCHING
	========================================= */

	async function fetchStep(action = "current") {
		let lastError = null;

		for (const endpoint of state.endpoints) {
			try {
				const url = new URL(endpoint, window.location.origin);
				url.searchParams.set("action", action);

				const response = await fetch(url.toString(), { credentials: "same-origin" });
				if (!response.ok) {
					lastError = new Error(`HTTP ${response.status}`);
					continue;
				}

				const data = await response.json();
				return normalizePayload(data);
			} catch (error) {
				lastError = error;
			}
		}

		throw lastError || new Error("No se pudo cargar el paso educativo");
	}

	async function nextStep() {
		try {
			if (state.animationLock) return null;
			state.animationLock = true;

			const stepData = await fetchStep("next");
			state.currentStepIndex = stepData?.current_step_index ?? state.currentStepIndex + 1;
			state.totalSteps = stepData?.total_steps ?? state.totalSteps;
			state.currentStep = stepData?.step || stepData;
			state.history.push(stepData);

			updateMathPanel(stepData);

			if (state.socket && state.socket.emit) {
				state.socket.emit("forward_step", stepData);
			}

			return stepData;
		} catch (error) {
			console.error(error);
			showStatus(`No se pudo avanzar: ${error.message}`, "error");
			return null;
		} finally {
			state.animationLock = false;
		}
	}

	async function previousStep() {
		try {
			if (state.animationLock) return null;
			state.animationLock = true;

			const stepData = await fetchStep("previous");
			state.currentStepIndex = stepData?.current_step_index ?? Math.max(0, state.currentStepIndex - 1);
			state.totalSteps = stepData?.total_steps ?? state.totalSteps;
			state.currentStep = stepData?.step || stepData;

			updateMathPanel(stepData);

			if (state.socket && state.socket.emit) {
				state.socket.emit("backward_step", stepData);
			}

			return stepData;
		} catch (error) {
			console.error(error);
			showStatus(`No se pudo retroceder: ${error.message}`, "error");
			return null;
		} finally {
			state.animationLock = false;
		}
	}

	function playStepMode() {
		if (state.isPlaying) return;

		state.isPlaying = true;
		setButtonsState();
		showStatus("Modo paso a paso en reproducción.", "success");

		state.autoplayTimer = setInterval(async () => {
			if (!state.isPlaying) return;
			const step = await nextStep();
			if (!step || step.current_step_index >= (step.total_steps - 1)) {
				pauseStepMode();
			}
		}, 1200);
	}

	function pauseStepMode() {
		state.isPlaying = false;
		if (state.autoplayTimer) {
			clearInterval(state.autoplayTimer);
			state.autoplayTimer = null;
		}
		setButtonsState();
		showStatus("Modo paso a paso pausado.", "warning");
	}

	/* =========================================
	   SOCKET.IO
	========================================= */

	function initSocket() {
		if (typeof window.io !== "function") {
			showStatus("Socket.IO no está disponible; se usará solo fetch.", "warning");
			return null;
		}

		const socket = window.io({ transports: ["websocket", "polling"] });

		socket.on("connect", () => {
			state.isConnected = true;
			showStatus("Sincronización educativa activa.", "success");
		});

		socket.on("disconnect", () => {
			state.isConnected = false;
			showStatus("Conexión en tiempo real desconectada.", "warning");
		});

		socket.on("forward_step", (payload) => {
			const data = normalizePayload(payload);
			if (data) {
				state.currentStep = data.step || data;
				state.currentStepIndex = data.current_step_index ?? state.currentStepIndex;
				state.totalSteps = data.total_steps ?? state.totalSteps;
				updateMathPanel(data);
			}
		});

		socket.on("backward_step", (payload) => {
			const data = normalizePayload(payload);
			if (data) {
				state.currentStep = data.step || data;
				state.currentStepIndex = data.current_step_index ?? state.currentStepIndex;
				state.totalSteps = data.total_steps ?? state.totalSteps;
				updateMathPanel(data);
			}
		});

		socket.on("gradient_update", (payload) => {
			const data = normalizePayload(payload);
			if (!data) return;

			const step = data.step || data;
			const formulaEl = $id("step-formula");
			const summaryEl = $id("step-summary");
			if (formulaEl) formulaEl.textContent = step.formula || step.operation || "Actualización de gradientes";
			if (summaryEl) summaryEl.textContent = toPlainText(step);

			highlightActiveConnections({ direction: "backward", step });
		});

		return socket;
	}

	/* =========================================
	   SYNC WITH visualization.js
	========================================= */

	function syncWithVisualization(stepData) {
		if (!stepData) return;
		const step = stepData.step || stepData;
		const matrices = step.matrices || {};

		if (window.updateActivations) {
			window.updateActivations({
				activations: {
					input: matrices.X || step.input_values,
					hidden: matrices.a_hidden || matrices.A1 || step.hidden_activations,
					output: matrices.a_output || matrices.A2 || step.output_values,
				},
			});
		}

		if (window.updateWeights) {
			window.updateWeights({
				weights: {
					W_input_hidden: matrices.W_input_hidden || matrices.W1 || null,
					W_hidden_output: matrices.W_hidden_output || matrices.W2 || null,
					b_hidden: matrices.b_hidden || null,
					b_output: matrices.b_output || null,
				},
			});
		}

		if (window.updateNeuronColors) {
			window.updateNeuronColors({
				input: matrices.X || step.input_values,
				hidden: matrices.a_hidden || matrices.A1 || step.hidden_activations,
				output: matrices.a_output || matrices.A2 || step.output_values,
			});
		}
	}

	/* =========================================
	   INITIALIZATION
	========================================= */

	function bindEvents() {
		const nextBtn = $id("next-step-btn");
		const prevBtn = $id("previous-step-btn");
		const playBtn = $id("play-step-btn");
		const pauseBtn = $id("pause-step-btn");

		if (nextBtn) nextBtn.addEventListener("click", async () => {
			const data = await nextStep();
			syncWithVisualization(data);
		});

		if (prevBtn) prevBtn.addEventListener("click", async () => {
			const data = await previousStep();
			syncWithVisualization(data);
		});

		if (playBtn) playBtn.addEventListener("click", playStepMode);
		if (pauseBtn) pauseBtn.addEventListener("click", pauseStepMode);
	}

	async function loadInitialStep() {
		try {
			const data = await fetchStep("current");
			if (data) {
				state.currentStepIndex = data.current_step_index ?? 0;
				state.totalSteps = data.total_steps ?? 0;
				state.currentStep = data.step || data;
				state.history.push(data);
				updateMathPanel(data);
				syncWithVisualization(data);
			}
		} catch (error) {
			showStatus("No fue posible cargar el paso inicial.", "warning");
		}
	}

	function exposeGlobals() {
		window.nextStep = nextStep;
		window.previousStep = previousStep;
		window.playStepMode = playStepMode;
		window.pauseStepMode = pauseStepMode;
		window.renderCurrentStep = renderCurrentStep;
		window.updateMathPanel = updateMathPanel;
		window.highlightActiveConnections = highlightActiveConnections;
	}

	document.addEventListener("DOMContentLoaded", () => {
		appendControlButtons();
		exposeGlobals();
		state.socket = initSocket();
		bindEvents();
		setButtonsState();
		hideStatus();
		loadInitialStep();
	});

})();
