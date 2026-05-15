/* =========================================
   REAL TIME LOSS & ACCURACY CHARTS
========================================= */

let lossChart;
let accuracyChart;

function getCanvasElement(...ids) {

    for (const id of ids) {

        const element = document.getElementById(id);

        if (element) return element;

    }

    return null;

}

document.addEventListener("DOMContentLoaded", () => {

    initializeLossChart();
    initializeAccuracyChart();

});

/* =========================================
   LOSS CHART
========================================= */

function initializeLossChart() {

    const ctx = getCanvasElement("lossChart", "loss-chart");

    if (!ctx) return;

    lossChart = new Chart(ctx, {
        type: "line",
        data: {
            labels: [],
            datasets: [{
                label: "Loss",
                data: [],
                borderColor: "#0ea5e9",
                backgroundColor: "rgba(14,165,233,0.15)",
                tension: 0.3,
                fill: true,
                borderWidth: 3,
                pointRadius: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    labels: {
                        color: "white"
                    }
                }
            },

            scales: {

                x: {
                    ticks: {
                        color: "white"
                    },
                    grid: {
                        color: "rgba(255,255,255,0.05)"
                    }
                },

                y: {
                    ticks: {
                        color: "white"
                    },
                    grid: {
                        color: "rgba(255,255,255,0.05)"
                    }
                }

            }
        }
    });

    window.lossChart = lossChart;

}

/* =========================================
   ACCURACY CHART
========================================= */

function initializeAccuracyChart() {

    const ctx = getCanvasElement("accuracyChart", "accuracy-chart");

    if (!ctx) return;

    accuracyChart = new Chart(ctx, {
        type: "line",
        data: {
            labels: [],
            datasets: [{
                label: "Accuracy",
                data: [],
                borderColor: "#f97316",
                backgroundColor: "rgba(249,115,22,0.15)",
                tension: 0.3,
                fill: true,
                borderWidth: 3,
                pointRadius: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    labels: {
                        color: "white"
                    }
                }
            },

            scales: {

                x: {
                    ticks: {
                        color: "white"
                    },
                    grid: {
                        color: "rgba(255,255,255,0.05)"
                    }
                },

                y: {
                    min: 0,
                    max: 100,
                    ticks: {
                        color: "white"
                    },
                    grid: {
                        color: "rgba(255,255,255,0.05)"
                    }
                }

            }
        }
    });

    window.accuracyChart = accuracyChart;

}

/* =========================================
   UPDATE CHARTS
========================================= */

function updateLossChart(epoch, lossValue) {

    if (!lossChart) return;

    lossChart.data.labels.push(epoch);
    lossChart.data.datasets[0].data.push(lossValue);

    lossChart.update();
    window.lossChart = lossChart;

}

function updateAccuracyChart(epoch, accuracyValue) {

    if (!accuracyChart) return;

    accuracyChart.data.labels.push(epoch);
    accuracyChart.data.datasets[0].data.push(accuracyValue);

    accuracyChart.update();
    window.accuracyChart = accuracyChart;

}

/* =========================================
   RESET CHARTS
========================================= */

function resetCharts() {

    if (lossChart) {
        lossChart.data.labels = [];
        lossChart.data.datasets[0].data = [];
        lossChart.update();
    }

    if (accuracyChart) {
        accuracyChart.data.labels = [];
        accuracyChart.data.datasets[0].data = [];
        accuracyChart.update();
    }

    window.lossChart = lossChart;
    window.accuracyChart = accuracyChart;

}

/* =========================================
   EXPORT CHART
========================================= */

function exportChart(chartId, filename) {

    const canvas = document.getElementById(chartId);

    if (!canvas) return;

    const image = canvas.toDataURL("image/png");

    const link = document.createElement("a");
    link.href = image;
    link.download = filename;

    link.click();

}