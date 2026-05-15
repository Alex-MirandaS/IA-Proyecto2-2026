/* =========================================
   CAMERA HANDLER - PREDICTION VIEW
========================================= */

let video;
let canvas;
let context;
let stream;
let imageCaptured = false;

document.addEventListener("DOMContentLoaded", () => {

    // Usar IDs correctos del HTML de prediction.html
    video = document.getElementById("camera-stream");
    canvas = document.getElementById("capture-canvas");

    if (canvas) {
        context = canvas.getContext("2d");
    }

    // Iniciar cámara automáticamente al cargar
    startCameraAutomatically();

    // Vincular eventos de botones
    const captureBtn = document.getElementById("capture-btn");
    const predictBtn = document.getElementById("predict-btn");

    if (captureBtn) {
        captureBtn.addEventListener("click", captureImage);
    }

    if (predictBtn) {
        predictBtn.addEventListener("click", sendImageToPrediction);
    }

});

/* =========================================
   START CAMERA AUTOMATICALLY
========================================= */

async function startCameraAutomatically() {

    try {

        stream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: "user",
                width: { ideal: 640 },
                height: { ideal: 480 }
            },
            audio: false
        });

        if (video) {
            video.srcObject = stream;
            video.onloadedmetadata = () => {
                video.play();
            };
        }

        console.log("✓ Cámara iniciada automáticamente");

    } catch (error) {

        console.error("Error al acceder a la cámara:", error);
        showStatus("❌ No se puede acceder a la cámara. Verifica los permisos.", "error");

    }

}

/* =========================================
   CAPTURE IMAGE FROM CAMERA
========================================= */

function captureImage() {

    if (!video || !canvas) {
        showStatus("⚠️ La cámara no está lista", "warning");
        return;
    }

    try {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        if (!context) {
            context = canvas.getContext("2d");
        }

        context.drawImage(video, 0, 0);

        imageCaptured = true;
        showStatus("✓ Imagen capturada correctamente", "success");
        
        // Mostrar feedback visual
        displayCapturedPreview();

    } catch (error) {
        console.error("Error capturando imagen:", error);
        showStatus("❌ Error al capturar imagen", "error");
    }

}

/* =========================================
   SEND IMAGE TO BACKEND FOR PREDICTION
========================================= */

async function sendImageToPrediction() {

    if (!imageCaptured || !canvas) {
        showStatus("⚠️ Primero captura una imagen", "warning");
        return;
    }

    try {
        // Mostrar estado de procesamiento
        showStatus("⏳ Procesando predicción...", "info");

        const imageData = canvas.toDataURL("image/png");

        // Paso 1: Subir imagen al servidor
        const uploadResponse = await fetch("/prediction/upload", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                image: imageData
            })
        });

        if (!uploadResponse.ok) {
            throw new Error("Error al subir imagen");
        }

        const uploadResult = await uploadResponse.json();

        if (!uploadResult.success) {
            throw new Error(uploadResult.error || "Error desconocido al subir imagen");
        }

        // Paso 2: Realizar predicción
        const predictResponse = await fetch("/prediction/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                include_hidden: true
            })
        });

        if (!predictResponse.ok) {
            throw new Error("Error al realizar predicción");
        }

        const predictionResult = await predictResponse.json();

        if (!predictionResult.success) {
            throw new Error(predictionResult.error || "Error desconocido en predicción");
        }

        // Mostrar resultados
        displayPrediction(predictionResult.data);
        showStatus("✓ ¡Predicción completada!", "success");

    } catch (error) {
        console.error("Error en predicción:", error);
        showStatus("❌ Error: " + error.message, "error");
    }

}

/* =========================================
   DISPLAY PREDICTION RESULTS
========================================= */

function displayPrediction(data) {

    // Mostrar dígito predicho y confianza
    const predictionResult = document.getElementById("prediction-result");
    if (predictionResult) {
        const confidence = ((data.confidence || 0) * 100).toFixed(2);
        predictionResult.innerHTML = `
            <div class="prediction-card-result">
                <div class="prediction-digit-large">${data.predicted_digit}</div>
                <div class="prediction-confidence-text">
                    <p>Confianza: <strong>${confidence}%</strong></p>
                </div>
            </div>
        `;
    }

    // Mostrar barras de probabilidad para cada dígito
    const probContainer = document.getElementById("probabilities-container");
    if (probContainer && data.probabilities) {
        let probHTML = "";
        const probs = data.probabilities;
        
        for (let i = 0; i < probs.length; i++) {
            const prob = probs[i];
            const percentage = ((prob || 0) * 100).toFixed(1);
            const isMax = i === data.predicted_digit ? "active" : "";
            
            probHTML += `
                <div class="probability-bar-item ${isMax}">
                    <div class="prob-label">${i}</div>
                    <div class="prob-bar-wrapper">
                        <div class="prob-bar-fill" style="width: ${percentage}%;"></div>
                    </div>
                    <div class="prob-value">${percentage}%</div>
                </div>
            `;
        }
        
        probContainer.innerHTML = probHTML;
    }

}

/* =========================================
   DISPLAY VISUAL FEEDBACK FOR CAPTURE
========================================= */

function displayCapturedPreview() {
    // Animación del botón de captura
    const captureBtn = document.getElementById("capture-btn");
    if (captureBtn) {
        captureBtn.style.transform = "scale(0.95)";
        setTimeout(() => {
            captureBtn.style.transform = "scale(1)";
        }, 100);
    }
}

/* =========================================
   DISPLAY STATUS MESSAGES
========================================= */

function showStatus(message, type = "info") {

    let status = document.getElementById("camera-status");

    // Crear elemento de estado si no existe
    if (!status) {
        status = document.createElement("div");
        status.id = "camera-status";
        status.style.cssText = `
            position: fixed;
            top: 20px;
            right: 20px;
            padding: 15px 20px;
            border-radius: 8px;
            font-weight: 500;
            z-index: 1000;
            max-width: 400px;
            animation: slideIn 0.3s ease-out;
        `;
        document.body.appendChild(status);
    }

    // Aplicar estilos según el tipo
    const bgColors = {
        success: "#10b981",
        error: "#ef4444",
        warning: "#f59e0b",
        info: "#3b82f6"
    };

    status.textContent = message;
    status.style.backgroundColor = bgColors[type] || bgColors.info;
    status.style.color = "white";
    status.style.display = "block";

    // Auto-ocultar después de 4 segundos (excepto errores)
    if (type !== "error") {
        setTimeout(() => {
            status.style.display = "none";
        }, 4000);
    }

}

/* =========================================
   ANIMATION KEYFRAMES
========================================= */

const style = document.createElement("style");
style.textContent = `
    @keyframes slideIn {
        from {
            transform: translateX(400px);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
`;
document.head.appendChild(style);
