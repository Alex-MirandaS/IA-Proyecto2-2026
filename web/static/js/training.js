/* =========================================
   TRAINING DASHBOARD CONTROLLER
========================================= */

(function () {
	"use strict";

	const state = {
		isTraining: false,
		isPaused: false,
		datasetLoaded: false,
		socket: null,
		statusTimer: null,
		endpoints: {
			start: ["/training/start", "/api/training/start-training", "/start-training"],
			stop: ["/training/stop", "/api/training/stop-training", "/stop-training"],
			status: ["/training/status", "/api/training/training-status", "/training-status"],
			pause: ["/training/edu/pause", "/api/training/edu/pause"],
			resume: ["/training/edu/resume", "/api/training/edu/resume"],
		},
		metrics: {
			epoch: 0,
			iteration: 0,
			accuracy: 0,
			loss: 0,
			running: false,
		},
	};


	/* =========================================
	   DATASET UPLOAD HELPERS
	========================================= */

	function setDatasetStatus(text, klass) {
		const el = $("dataset-status");
		if (el) el.textContent = text;
		if (klass) el.className = klass;
	}

	function updateDatasetInfo(info) {
		if (info.filename) $("dataset-filename").textContent = info.filename;
		if (info.total_images !== undefined) $("dataset-total-images").textContent = String(info.total_images);
		if (info.total_classes !== undefined) $("dataset-total-classes").textContent = String(info.total_classes);
		if (Array.isArray(info.labels)) $("dataset-labels").textContent = JSON.stringify(info.labels);
	}

	async function uploadDatasetFile(file) {
		if (!file) return null;
		setDatasetStatus("subiendo", "status-uploading");
		const formData = new FormData();
		formData.append("dataset_zip", file);

		try {
			const resp = await fetch('/training/upload-dataset', {
				method: 'POST',
				body: formData,
				credentials: 'same-origin',
			});

			const text = await resp.text();
			let data = null;
			try { data = text ? JSON.parse(text) : {}; } catch (_) { data = { success: false, error: text }; }

			if (!resp.ok || data.success === false) {
				setDatasetStatus('error', 'status-error');
				showMessage(data.error || 'Error al subir dataset', 'error');
				state.datasetLoaded = false;
				return null;
			}

			// Success
			setDatasetStatus('dataset listo', 'status-ready');
			updateDatasetInfo({
				filename: file.name,
				total_images: data.data?.total_images ?? 0,
				total_classes: data.data?.total_classes ?? 0,
				labels: data.data?.labels_detected ?? [],
			});
			state.datasetLoaded = true;
			showMessage('Dataset cargado correctamente.', 'success');
			return data.data;

		} catch (error) {
			console.error(error);
			setDatasetStatus('error', 'status-error');
			showMessage(`Error subiendo dataset: ${error.message}`, 'error');
			state.datasetLoaded = false;
			return null;
		}
	}

	/* =========================================
	   DOM HELPERS
	========================================= */

	function $(id) {
		return document.getElementById(id);
	}

	function toPercent(value) {
		if (value === null || value === undefined || Number.isNaN(Number(value))) return 0;
		const num = Number(value);
		return num <= 1 ? num * 100 : num;
	}

	function formatLoss(value) {
		if (value === null || value === undefined || Number.isNaN(Number(value))) return "0.0000";
		return Number(value).toFixed(4);
	}

	function formatAccuracy(value) {
		return `${toPercent(value).toFixed(2)}%`;
	}

	function ensureFeedbackArea() {
		let feedback = $("training-feedback");
		if (feedback) return feedback;

		const header = document.querySelector(".page-header");
		if (!header) return null;

		feedback = document.createElement("div");
		feedback.id = "training-feedback";
		feedback.style.marginTop = "16px";
		feedback.style.padding = "12px 16px";
		feedback.style.borderRadius = "12px";
		feedback.style.fontWeight = "600";
		feedback.style.display = "none";
		header.appendChild(feedback);
		return feedback;
	}

	function showMessage(message, type = "info") {
		const feedback = ensureFeedbackArea();
		if (!feedback) return;

		const colors = {
			success: { bg: "#ecfdf5", text: "#065f46", border: "#10b981" },
			info: { bg: "#eff6ff", text: "#1e40af", border: "#3b82f6" },
			warning: { bg: "#fffbeb", text: "#92400e", border: "#f59e0b" },
			error: { bg: "#fef2f2", text: "#991b1b", border: "#ef4444" },
		};

		const theme = colors[type] || colors.info;
		feedback.textContent = message;
		feedback.style.display = "block";
		feedback.style.background = theme.bg;
		feedback.style.color = theme.text;
		feedback.style.border = `1px solid ${theme.border}`;
	}

	function hideMessage() {
		const feedback = $("training-feedback");
		if (!feedback) return;
		feedback.style.display = "none";
	}

	function ensureMetricsLayout() {
		const statsContainer = document.querySelector(".training-stats");
		if (!statsContainer) return;

		if (!$("iteration-value")) {
			const card = document.createElement("div");
			card.className = "stat-card";
			card.innerHTML = '<h3>Iteración</h3><span id="iteration-value">0</span>';
			statsContainer.appendChild(card);
		}

		if (!$("status-value")) {
			const card = document.createElement("div");
			card.className = "stat-card";
			card.innerHTML = '<h3>Estado</h3><span id="status-value">idle</span>';
			statsContainer.appendChild(card);
		}

		let progressWrap = $("training-progress-wrap");
		if (!progressWrap) {
			progressWrap = document.createElement("div");
			progressWrap.id = "training-progress-wrap";
			progressWrap.className = "card";
			progressWrap.style.marginTop = "20px";
			progressWrap.innerHTML = `
				<div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:10px;">
					<h3 style="margin:0;color:var(--primary-blue);">Progreso del entrenamiento</h3>
					<span id="progress-text" style="font-weight:600;color:var(--gray);">0%</span>
				</div>
				<div style="width:100%;height:14px;background:#e5e7eb;border-radius:999px;overflow:hidden;">
					<div id="training-progress-bar" style="width:0%;height:100%;background:linear-gradient(90deg,var(--orange),#f59e0b);transition:width 0.25s ease;"></div>
				</div>
			`;
			statsContainer.parentElement.appendChild(progressWrap);
		}
	}

	function getStatusValue() {
		const statusEl = $("status-value");
		return statusEl ? statusEl.textContent.trim().toLowerCase() : "idle";
	}

	function setButtonState({ running = state.isTraining, paused = state.isPaused } = {}) {
		const startBtn = $("start-training-btn");
		const stopBtn = $("stop-training-btn");
		const pauseBtn = $("pause-training-btn");
		const resetBtn = $("reset-training-btn");

		if (startBtn) startBtn.disabled = running && !paused;
		if (stopBtn) stopBtn.disabled = !running && !paused;
		if (pauseBtn) {
			pauseBtn.textContent = paused ? "Reanudar" : "Pausar";
			pauseBtn.disabled = !running;
		}
		if (resetBtn) resetBtn.disabled = running;
	}

	function ensureResetButton() {
		const group = document.querySelector(".training-buttons");
		if (!group || $("reset-training-btn")) return;

		const button = document.createElement("button");
		button.id = "reset-training-btn";
		button.className = "btn-secondary";
		button.textContent = "Reiniciar";
		group.appendChild(button);
	}

	function resetUiState() {
		state.metrics = {
			epoch: 0,
			iteration: 0,
			accuracy: 0,
			loss: 0,
			running: false,
		};
		state.isTraining = false;
		state.isPaused = false;

		updateMetrics(state.metrics);
		updateProgressBar(0, "0%");
		if (typeof window.resetCharts === "function") {
			window.resetCharts();
		}
		setButtonState({ running: false, paused: false });
	}

	async function requestJson(paths, options) {
		let lastError = null;

		for (const path of paths) {
			try {
				const response = await fetch(path, {
					credentials: "same-origin",
					headers: { "Content-Type": "application/json" },
					...options,
				});

				if (response.status === 404) {
					lastError = new Error(`404 at ${path}`);
					continue;
				}

				const text = await response.text();
				let data = null;
				try {
					data = text ? JSON.parse(text) : {};
				} catch (parseError) {
					data = { success: false, error: text || "Respuesta no JSON" };
				}

				return { ok: response.ok, status: response.status, data, path };
			} catch (error) {
				lastError = error;
			}
		}

		throw lastError || new Error("No se pudo contactar con el backend");
	}

	function applyMetricsFromPayload(payload = {}) {
		state.metrics.epoch = Number(payload.epoch ?? payload.current_epoch ?? state.metrics.epoch ?? 0);
		state.metrics.iteration = Number(payload.iteration ?? payload.current_iteration ?? state.metrics.iteration ?? 0);
		state.metrics.loss = payload.loss ?? state.metrics.loss ?? 0;
		state.metrics.accuracy = payload.accuracy ?? state.metrics.accuracy ?? 0;
		state.metrics.running = Boolean(payload.running ?? payload.status === "started");

		updateMetrics(state.metrics);

		const progress = payload.progress ?? payload.percentage ?? null;
		if (progress !== null && progress !== undefined) {
			updateProgressBar(toPercent(progress), `${toPercent(progress).toFixed(0)}%`);
		}

		if (payload.loss !== undefined && payload.loss !== null) {
			updateLossChart(state.metrics.epoch, payload.loss);
		}

		if (typeof window.updateAccuracyChart === "function" && payload.accuracy !== undefined && payload.accuracy !== null) {
			window.updateAccuracyChart(state.metrics.epoch, toPercent(payload.accuracy));
		}
	}

	/* =========================================
	   SOCKET.IO
	========================================= */

	function initSocket() {
		if (typeof window.io !== "function") {
			showMessage("SocketIO no está disponible. Se usará polling.", "warning");
			return null;
		}

		const socket = window.io({ transports: ["websocket", "polling"] });

		socket.on("connect", () => {
			showMessage("Conectado a la comunicación en tiempo real.", "success");
		});

		socket.on("disconnect", () => {
			showMessage("Conexión en tiempo real desconectada.", "warning");
		});

		socket.on("training_started", (payload) => {
			state.isTraining = true;
			state.isPaused = false;
			showMessage("Entrenamiento iniciado.", "success");
			applyMetricsFromPayload(payload || {});
			setButtonState({ running: true, paused: false });
		});

		socket.on("training_progress", (payload) => {
			applyMetricsFromPayload(payload || {});
			updateProgressBar(
				Math.min(100, toPercent(payload?.progress ?? payload?.percentage ?? 0)),
				`${Math.min(100, toPercent(payload?.progress ?? payload?.percentage ?? 0)).toFixed(0)}%`
			);
		});

		socket.on("training_finished", (payload) => {
			state.isTraining = false;
			state.isPaused = false;
			showMessage("Entrenamiento finalizado.", "success");
			applyMetricsFromPayload(payload || {});
			updateProgressBar(100, "100%");
			setButtonState({ running: false, paused: false });
		});

		socket.on("training_state", (payload) => {
			if (!payload) return;
			if (payload.status === "started") {
				state.isTraining = true;
				setButtonState({ running: true, paused: false });
			}
			if (payload.status === "completed") {
				state.isTraining = false;
				updateProgressBar(100, "100%");
				setButtonState({ running: false, paused: false });
			}
			if (payload.status === "error") {
				state.isTraining = false;
				showMessage(payload.message || "Error durante el entrenamiento.", "error");
				setButtonState({ running: false, paused: false });
			}
		});

		socket.on("training_error", (payload) => {
			state.isTraining = false;
			showMessage(payload?.error || "Ocurrió un error en el entrenamiento.", "error");
			setButtonState({ running: false, paused: false });
		});

		return socket;
	}

	/* =========================================
	   VISUAL UPDATES
	========================================= */

	function updateMetrics(metrics) {
		const epochEl = $("epoch-value");
		const iterationEl = $("iteration-value");
		const accuracyEl = $("accuracy-value");
		const lossEl = $("loss-value");
		const statusEl = $("status-value");

		if (epochEl) epochEl.textContent = String(metrics.epoch ?? 0);
		if (iterationEl) iterationEl.textContent = String(metrics.iteration ?? 0);
		if (accuracyEl) accuracyEl.textContent = formatAccuracy(metrics.accuracy);
		if (lossEl) lossEl.textContent = formatLoss(metrics.loss);
		if (statusEl) {
			const statusText = metrics.running ? (state.isPaused ? "paused" : "running") : "idle";
			statusEl.textContent = statusText;
		}
	}

	function updateProgressBar(percent, label) {
		const bar = $("training-progress-bar");
		const text = $("progress-text");
		const value = Math.max(0, Math.min(100, Number(percent) || 0));

		if (bar) bar.style.width = `${value}%`;
		if (text) text.textContent = label || `${value.toFixed(0)}%`;
	}

	function updateLossChart(epoch, lossValue) {
		const chart = window.lossChart;
		if (!chart || !chart.data) return;

		const labels = chart.data.labels || [];
		const data = chart.data.datasets?.[0]?.data || [];
		const lastIndex = labels.length - 1;

		if (lastIndex >= 0 && String(labels[lastIndex]) === String(epoch)) {
			data[lastIndex] = Number(lossValue);
		} else {
			labels.push(epoch);
			data.push(Number(lossValue));
		}

		chart.data.labels = labels;
		chart.data.datasets[0].data = data;
		chart.update();
		window.lossChart = chart;
	}

	/* =========================================
	   HTTP ACTIONS
	========================================= */

	async function startTraining() {
		try {
			hideMessage();

			if (!state.datasetLoaded) {
				showMessage('Debe cargar un dataset antes de iniciar el entrenamiento.', 'warning');
				setButtonState({ running: false, paused: false });
				return null;
			}

			const epochs = Number($("epochs")?.value || 100);
			const learningRate = Number($("learning-rate")?.value || 0.01);
			const batchSize = Number($("batch-size")?.value || 32);

			const payload = {
				epochs,
				learning_rate: learningRate,
				batch_size: batchSize,
				debug_mode: false,
				training_mode: "interactive",
			};

			const result = await requestJson(state.endpoints.start, {
				method: "POST",
				body: JSON.stringify(payload),
			});

			if (!result.ok || (result.data && result.data.success === false)) {
				const message = result.data?.error || "No se pudo iniciar el entrenamiento.";
				showMessage(message, "error");
				throw new Error(message);
			}

			state.isTraining = true;
			state.isPaused = false;
			applyMetricsFromPayload(result.data?.data || result.data || {});
			updateProgressBar(0, "0%");
			showMessage("Entrenamiento iniciado.", "success");
			setButtonState({ running: true, paused: false });

			return result.data;
		} catch (error) {
			console.error(error);
			showMessage(`Error al iniciar entrenamiento: ${error.message}`, "error");
			setButtonState({ running: false, paused: false });
			return null;
		}
	}

	async function stopTraining() {
		try {
			const result = await requestJson(state.endpoints.stop, {
				method: "POST",
				body: JSON.stringify({ reason: "frontend_request" }),
			});

			if (!result.ok && result.status !== 202) {
				const message = result.data?.error || "No se pudo detener el entrenamiento.";
				showMessage(message, "error");
				throw new Error(message);
			}

			state.isTraining = false;
			state.isPaused = false;
			showMessage("Detención solicitada.", "warning");
			setButtonState({ running: false, paused: false });
			return result.data;
		} catch (error) {
			console.error(error);
			showMessage(`Error al detener entrenamiento: ${error.message}`, "error");
			return null;
		}
	}

	async function restartTraining() {
		try {
			await stopTraining();
			resetUiState();
			setTimeout(() => {
				startTraining();
			}, 350);
		} catch (error) {
			console.error(error);
			showMessage(`Error al reiniciar entrenamiento: ${error.message}`, "error");
		}
	}

	async function togglePauseTraining() {
		try {
			const target = state.isPaused ? state.endpoints.resume : state.endpoints.pause;
			const result = await requestJson(target, { method: "POST", body: JSON.stringify({}) });

			if (!result.ok && result.status !== 200) {
				throw new Error(result.data?.error || "No se pudo cambiar el estado de pausa.");
			}

			state.isPaused = !state.isPaused;
			showMessage(state.isPaused ? "Entrenamiento pausado." : "Entrenamiento reanudado.", "info");
			setButtonState({ running: true, paused: state.isPaused });
		} catch (error) {
			console.error(error);
			showMessage(`Error de pausa/reanudación: ${error.message}`, "error");
		}
	}

	async function fetchTrainingStatus() {
		try {
			const result = await requestJson(state.endpoints.status, { method: "GET", headers: undefined });

			if (!result.ok && result.status !== 200) {
				return null;
			}

			const data = result.data?.data || result.data || {};
			applyMetricsFromPayload(data);

			state.isTraining = Boolean(data.running);
			if (typeof data.running === "boolean") {
				setButtonState({ running: data.running, paused: state.isPaused });
			}

			if (data.running && data.progress !== undefined) {
				updateProgressBar(toPercent(data.progress), `${toPercent(data.progress).toFixed(0)}%`);
			}

			return data;
		} catch (error) {
			console.error(error);
			return null;
		}
	}

	/* =========================================
	   INITIALIZATION
	========================================= */

	function bindEvents() {
		const startBtn = $("start-training-btn");
		const stopBtn = $("stop-training-btn");
		const pauseBtn = $("pause-training-btn");
		const resetBtn = $("reset-training-btn");

		const fileInput = $("dataset-zip-input");
		const uploadBtn = $("upload-dataset-btn");

		if (fileInput) {
			fileInput.addEventListener('change', (ev) => {
				const f = ev.target.files && ev.target.files[0];
				if (f) $("dataset-filename").textContent = f.name;
				setDatasetStatus('listo para subir', 'status-ready');
			});
		}

		if (uploadBtn) {
			uploadBtn.addEventListener('click', async (ev) => {
				ev.preventDefault();
				const f = fileInput && fileInput.files && fileInput.files[0];
				if (!f) { showMessage('Seleccione un archivo .zip primero.', 'warning'); return; }
				setDatasetStatus('subiendo', 'status-uploading');
				await uploadDatasetFile(f);
			});
		}

		if (startBtn) startBtn.addEventListener("click", startTraining);
		if (stopBtn) stopBtn.addEventListener("click", stopTraining);
		if (pauseBtn) pauseBtn.addEventListener("click", togglePauseTraining);
		if (resetBtn) resetBtn.addEventListener("click", restartTraining);
	}

	function startStatusPolling() {
		if (state.statusTimer) clearInterval(state.statusTimer);
		state.statusTimer = setInterval(fetchTrainingStatus, 3000);
	}

	function exposeGlobals() {
		window.startTraining = startTraining;
		window.stopTraining = stopTraining;
		window.fetchTrainingStatus = fetchTrainingStatus;
		window.updateMetrics = updateMetrics;
		window.updateProgressBar = updateProgressBar;
		window.updateLossChart = updateLossChart;
		window.restartTraining = restartTraining;
	}

	document.addEventListener("DOMContentLoaded", () => {
		ensureMetricsLayout();
		ensureResetButton();
		bindEvents();
		exposeGlobals();

		state.socket = initSocket();
		updateMetrics(state.metrics);
		updateProgressBar(0, "0%");
		setButtonState({ running: false, paused: false });
		startStatusPolling();

		// Sincronización inicial con el backend.
		fetchTrainingStatus();

		// Inicializar estado del dataset
		if ($("dataset-status")) setDatasetStatus('no cargado', 'status-idle');
	});

})();
