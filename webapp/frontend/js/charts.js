/**
 * Chart.js managers for training and experiment statistics.
 */

function chartColors() {
    return {
        grid: '#333',
        ticks: '#aaa',
        legend: '#eee',
        trainLoss: '#4fc3f7',
        valLoss: '#ab47bc',
        lr: '#ffa726',
        ppl: '#66bb6a',
    };
}

function baseChartOptions(extraScales = {}) {
    const colors = chartColors();
    return {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: {
            legend: {
                labels: { color: colors.legend }
            }
        },
        scales: {
            x: {
                grid: { color: colors.grid },
                ticks: { color: colors.ticks }
            },
            y: {
                grid: { color: colors.grid },
                ticks: { color: colors.ticks }
            },
            ...extraScales
        }
    };
}

class LiveTrainingChart {
    constructor() {
        const canvas = document.getElementById('live-training-chart');
        this.chart = null;
        if (!canvas) return;

        const colors = chartColors();
        this.chart = new Chart(canvas.getContext('2d'), {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: '\u8bad\u7ec3 loss',
                        data: [],
                        borderColor: colors.trainLoss,
                        backgroundColor: 'rgba(79, 195, 247, 0.10)',
                        tension: 0.25,
                        yAxisID: 'y',
                    },
                    {
                        label: '\u5b66\u4e60\u7387',
                        data: [],
                        borderColor: colors.lr,
                        backgroundColor: 'rgba(255, 167, 38, 0.10)',
                        tension: 0.25,
                        yAxisID: 'y1',
                    },
                ]
            },
            options: baseChartOptions({
                y1: {
                    type: 'linear',
                    position: 'right',
                    grid: { drawOnChartArea: false },
                    ticks: { color: colors.ticks }
                }
            })
        });
    }

    update(history) {
        if (!this.chart) return;
        const train = (history || []).filter(item => item.type === 'train');
        this.chart.data.labels = train.map(item => item.step);
        this.chart.data.datasets[0].data = train.map(item => item.loss);
        this.chart.data.datasets[1].data = train.map(item => item.learning_rate);
        this.chart.resize();
        this.chart.update();
    }

    clear() {
        this.update([]);
    }
}

class MetricsCharts {
    constructor() {
        this.lossChart = null;
        this.pplChart = null;
        this.init();
    }

    init() {
        const lossCanvas = document.getElementById('chart-loss');
        const pplCanvas = document.getElementById('chart-ppl');
        if (!lossCanvas || !pplCanvas) return;

        const colors = chartColors();
        this.lossChart = new Chart(lossCanvas.getContext('2d'), {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: '\u8bad\u7ec3 loss',
                        data: [],
                        borderColor: colors.trainLoss,
                        backgroundColor: 'rgba(79, 195, 247, 0.10)',
                        fill: true,
                        tension: 0.25
                    },
                    {
                        label: '\u9a8c\u8bc1 loss',
                        data: [],
                        borderColor: colors.valLoss,
                        backgroundColor: 'rgba(171, 71, 188, 0.10)',
                        fill: true,
                        tension: 0.25,
                        pointRadius: 4
                    }
                ]
            },
            options: baseChartOptions()
        });

        this.pplChart = new Chart(pplCanvas.getContext('2d'), {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: '\u9a8c\u8bc1 PPL',
                        data: [],
                        borderColor: colors.ppl,
                        backgroundColor: 'rgba(102, 187, 106, 0.10)',
                        fill: true,
                        tension: 0.25,
                        yAxisID: 'y'
                    },
                    {
                        label: '\u5b66\u4e60\u7387',
                        data: [],
                        borderColor: colors.lr,
                        backgroundColor: 'rgba(255, 167, 38, 0.10)',
                        fill: true,
                        tension: 0.25,
                        yAxisID: 'y1'
                    }
                ]
            },
            options: baseChartOptions({
                y1: {
                    type: 'linear',
                    position: 'right',
                    grid: { drawOnChartArea: false },
                    ticks: { color: colors.ticks }
                }
            })
        });
    }

    updateMetrics(metrics) {
        if (!this.lossChart || !this.pplChart) return;
        const trainingSteps = metrics.training_steps || [];
        const steps = trainingSteps.map(item => item.step);
        const validation = metrics.validation || [];
        const valSteps = validation.map(item => item.step);

        this.lossChart.data.labels = steps;
        this.lossChart.data.datasets[0].data = trainingSteps.map(item => item.loss);
        this.lossChart.data.datasets[1].data = steps.map(step => {
            const index = valSteps.indexOf(step);
            return index === -1 ? null : validation[index].loss;
        });
        this.lossChart.update();

        this.pplChart.data.labels = steps;
        this.pplChart.data.datasets[0].data = steps.map(step => {
            const index = valSteps.indexOf(step);
            return index === -1 ? null : validation[index].perplexity;
        });
        this.pplChart.data.datasets[1].data = trainingSteps.map(item => item.learning_rate);
        this.pplChart.update();
    }

    clear() {
        if (!this.lossChart || !this.pplChart) return;
        this.lossChart.data.labels = [];
        this.lossChart.data.datasets.forEach(dataset => {
            dataset.data = [];
        });
        this.lossChart.update();

        this.pplChart.data.labels = [];
        this.pplChart.data.datasets.forEach(dataset => {
            dataset.data = [];
        });
        this.pplChart.update();
    }
}

window.LiveTrainingChart = LiveTrainingChart;
window.MetricsCharts = MetricsCharts;
