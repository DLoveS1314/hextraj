/**
 * MixTRAJ Web App - Main entry point
 */

// Global state
let trajectoryMap = null;
let metricsCharts = null;
let liveTrainingChart = null;
let currentExperiment = null;
let currentSamples = [];
let currentModels = [];
let selectedSampleIndex = null;
let predictionMode = 'load';
let currentTrainingConfigs = [];
let currentDatasets = [];
let currentCheckpoints = [];
let currentHyperConfig = null;
let currentHyperValues = null;
let activeHyperTab = 'model';
let currentTrainingRunId = null;
let trainingPollTimer = null;
let liveTrainingHistory = [];

// DOM elements
const experimentSelect = document.getElementById('experiment-select');
const modelSelect = document.getElementById('model-select');
const statsExperimentSelect = document.getElementById('stats-experiment-select');
const btnLoadStats = document.getElementById('btn-load-stats');
const statsSummary = document.getElementById('stats-summary');
const sampleList = document.getElementById('sample-list');
const statusBar = document.getElementById('status-bar');
const loadingEl = document.getElementById('loading');
const btnPredict = document.getElementById('btn-predict');
const btnTestInference = document.getElementById('btn-test-inference');
const btnFit = document.getElementById('btn-fit');
const btnClear = document.getElementById('btn-clear');
const genConfigSelect = document.getElementById('gen-config-select');
const genNTrajectories = document.getElementById('gen-n-trajectories');
const genPointsPerTraj = document.getElementById('gen-points-per-traj');
const btnGenerateData = document.getElementById('btn-generate-data');
const genResult = document.getElementById('gen-result');

const trainingConfigSelect = document.getElementById('training-config-select');
const trainingExpName = document.getElementById('training-exp-name');
const trainingSeed = document.getElementById('training-seed');
const trainingSteps = document.getElementById('training-steps');
const datasetSelect = document.getElementById('dataset-select');
const checkpointSelect = document.getElementById('checkpoint-select');
const btnOpenHyperparams = document.getElementById('btn-open-hyperparams');
const hyperparamModal = document.getElementById('hyperparam-modal');
const btnCloseHyperparams = document.getElementById('btn-close-hyperparams');
const btnResetHyperparams = document.getElementById('btn-reset-hyperparams');
const btnSaveHyperparams = document.getElementById('btn-save-hyperparams');
const hyperBaseConfig = document.getElementById('hyper-base-config');
const hyperparamFields = document.getElementById('hyperparam-fields');
const btnStartTraining = document.getElementById('btn-start-training');
const btnResumeTraining = document.getElementById('btn-resume-training');
const btnStopTraining = document.getElementById('btn-stop-training');
const trainingStatus = document.getElementById('training-status');
const trainingExpLabel = document.getElementById('training-exp-label');
const trainingStepLabel = document.getElementById('training-step-label');
const trainingLossLabel = document.getElementById('training-loss-label');
const trainingProgressFill = document.getElementById('training-progress-fill');

const HYPERPARAM_FIELDS = [
    { group: 'model', path: 'model.hidden_size', label: '\u9690\u85cf\u5c42\u7ef4\u5ea6', type: 'number' },
    { group: 'model', path: 'model.n_layers', label: 'Transformer \u5c42\u6570', type: 'number' },
    { group: 'model', path: 'model.n_heads', label: '\u6ce8\u610f\u529b\u5934\u6570', type: 'number' },
    { group: 'model', path: 'model.n_kv_heads', label: 'KV \u5934\u6570', type: 'number' },
    { group: 'model', path: 'model.n_experts', label: 'MoE \u4e13\u5bb6\u6570', type: 'number' },
    { group: 'model', path: 'model.experts_per_token', label: '\u6bcf token \u6fc0\u6d3b\u4e13\u5bb6\u6570', type: 'number' },
    { group: 'model', path: 'model.sliding_window', label: '\u6ed1\u52a8\u7a97\u53e3', type: 'number' },
    { group: 'model', path: 'model.max_seq_len', label: '\u6700\u5927\u5e8f\u5217\u957f\u5ea6', type: 'number' },
    { group: 'data', path: 'data.dataset_dir', label: '\u6570\u636e\u76ee\u5f55', type: 'text' },
    { group: 'data', path: 'data.train_path', label: '\u8bad\u7ec3\u96c6\u8def\u5f84', type: 'text' },
    { group: 'data', path: 'data.val_path', label: '\u9a8c\u8bc1\u96c6\u8def\u5f84', type: 'text' },
    { group: 'data', path: 'data.test_path', label: '\u6d4b\u8bd5\u96c6\u8def\u5f84', type: 'text' },
    { group: 'data', path: 'data.context_length', label: '\u4e0a\u4e0b\u6587 token \u6570', type: 'number' },
    { group: 'data', path: 'data.prediction_length', label: '\u9884\u6d4b token \u6570', type: 'number' },
    { group: 'data', path: 'data.cell_token_length', label: '\u6bcf\u4e2a H3 cell token \u6570', type: 'number' },
    { group: 'data', path: 'tokenizer.resolution', label: 'H3 \u5206\u8fa8\u7387', type: 'number' },
    { group: 'training', path: 'training.learning_rate', label: '\u5b66\u4e60\u7387', type: 'number', step: '0.0001' },
    { group: 'training', path: 'training.optimizer', label: '\u4f18\u5316\u5668', type: 'select', options: ['adam', 'adamw', 'sgd'] },
    { group: 'training', path: 'training.weight_decay', label: '\u6743\u91cd\u8870\u51cf', type: 'number', step: '0.0001' },
    { group: 'training', path: 'training.num_steps', label: '\u8bad\u7ec3\u6b65\u6570', type: 'number' },
    { group: 'training', path: 'training.batch_size', label: '\u6279\u6b21\u5927\u5c0f', type: 'number' },
    { group: 'training', path: 'training.gradient_clip', label: '\u68af\u5ea6\u88c1\u526a', type: 'number', step: '0.1' },
    { group: 'training', path: 'training.gradient_accumulation_steps', label: '\u68af\u5ea6\u7d2f\u79ef\u6b65\u6570', type: 'number' },
    { group: 'training', path: 'training.log_steps', label: '\u65e5\u5fd7\u95f4\u9694', type: 'number' },
    { group: 'training', path: 'training.val_steps', label: '\u9a8c\u8bc1\u95f4\u9694', type: 'number' },
    { group: 'training', path: 'training.save_steps', label: '\u4fdd\u5b58 checkpoint \u95f4\u9694', type: 'number' },
    { group: 'training', path: 'training.keep_last_checkpoints', label: '\u4fdd\u7559\u6700\u65b0 checkpoint \u6570', type: 'number' },
    { group: 'generation', path: 'generation.num_cells', label: '\u751f\u6210 H3 cell \u6570', type: 'number' },
    { group: 'generation', path: 'generation.temperature', label: '\u91c7\u6837\u6e29\u5ea6', type: 'number', step: '0.1' },
    { group: 'generation', path: 'generation.top_k', label: 'Top-k', type: 'number' },
    { group: 'generation', path: 'generation.top_p', label: 'Top-p', type: 'number', step: '0.05' },
    { group: 'generation', path: 'output.experiment_name', label: '\u9ed8\u8ba4\u5b9e\u9a8c\u540d', type: 'text' },
    { group: 'generation', path: 'output.save_visualizations', label: '\u4fdd\u5b58\u53ef\u89c6\u5316', type: 'select', options: ['true', 'false'] }
];

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    trajectoryMap = new TrajectoryMap();
    metricsCharts = new MetricsCharts();
    liveTrainingChart = new LiveTrainingChart();
    initEventListeners();
    loadExperiments();
    loadModels();
    loadTrainingConfigs();
    loadDatasets();
    loadCheckpoints();
    restoreRunningTraining();
});

function initEventListeners() {
    // Tabs
    document.querySelectorAll('.tab').forEach(tab => {
        tab.addEventListener('click', () => switchTab(tab.dataset.tab));
    });
    
    // Experiment select
    experimentSelect.addEventListener('change', (e) => {
        const expId = e.target.value;
        if (expId) {
            selectDefaultModelForExperiment(expId);
            loadExperiment(expId);
        }
    });
    modelSelect.addEventListener('change', updateSelectedModelStatus);
    btnLoadStats.addEventListener('click', () => loadStatistics(statsExperimentSelect.value));
    statsExperimentSelect.addEventListener('change', () => {
        if (statsExperimentSelect.value) loadStatistics(statsExperimentSelect.value);
    });
    
    // Predict button
    btnPredict.addEventListener('click', runPrediction);
    btnTestInference.addEventListener('click', runTestInferenceSamples);

    // Data generation
    btnGenerateData.addEventListener('click', generateData);

    // Training controls
    datasetSelect.addEventListener('change', () => {
        if (hyperparamModal.classList.contains('active') && !datasetSelect.value) {
            loadSelectedHyperConfig();
            return;
        }
        applySelectedDatasetToHyperValues();
        if (hyperparamModal.classList.contains('active')) {
            renderHyperparamFields();
        }
    });
    btnStartTraining.addEventListener('click', () => startTraining(false));
    btnResumeTraining.addEventListener('click', () => startTraining(true));
    btnStopTraining.addEventListener('click', stopTraining);
    btnOpenHyperparams.addEventListener('click', openHyperparamModal);
    btnCloseHyperparams.addEventListener('click', closeHyperparamModal);
    btnResetHyperparams.addEventListener('click', loadSelectedHyperConfig);
    btnSaveHyperparams.addEventListener('click', saveHyperparamConfig);
    hyperBaseConfig.addEventListener('change', loadSelectedHyperConfig);
    document.querySelectorAll('.hyper-tab').forEach(tab => {
        tab.addEventListener('click', () => {
            captureActiveHyperInputs();
            activeHyperTab = tab.dataset.hyperTab;
            document.querySelectorAll('.hyper-tab').forEach(item => item.classList.toggle('active', item === tab));
            renderHyperparamFields();
        });
    });
    hyperparamModal.addEventListener('click', (event) => {
        if (event.target === hyperparamModal) closeHyperparamModal();
    });
    
    // Map controls
    btnFit.addEventListener('click', () => trajectoryMap.fitToFeatures());
    btnClear.addEventListener('click', () => {
        trajectoryMap.clearDrawing();
        updateStatus('已清除绘制内容');
        updatePredictButtonLabel();
    });
    
    // Prediction mode buttons
    document.querySelectorAll('.mode-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            predictionMode = btn.dataset.mode;
            updatePredictButtonLabel();
            
            // Show/hide forms
            document.getElementById('prediction-form-load').style.display = 
                predictionMode === 'load' ? 'block' : 'none';
            document.getElementById('prediction-form-draw').style.display = 
                predictionMode === 'draw' ? 'block' : 'none';
            
            // Enable/disable draw mode
            trajectoryMap.enableDrawMode(predictionMode === 'draw');
            trajectoryMap.clearDrawing();
        });
    });
}

function getTrainingConfigLabel(config) {
    const labels = {
        'demo_config.yaml': '演示配置',
        'full_training_paper.yaml': '完整训练配置'
    };
    const label = labels[config.name] || config.path;
    return `${label} (${config.name})`;
}

function populateSelect(selectEl, configs) {
    selectEl.innerHTML = '';
    configs.forEach(config => {
        const option = document.createElement('option');
        option.value = config.path;
        option.textContent = getTrainingConfigLabel(config);
        selectEl.appendChild(option);
    });
    const demo = configs.find(config => config.path.endsWith('demo_config.yaml'));
    if (demo) {
        selectEl.value = demo.path;
    }
}

async function loadTrainingConfigs() {
    try {
        const configs = await api.getTrainingConfigs();
        if (configs.length === 0) return;

        currentTrainingConfigs = configs;
        populateSelect(trainingConfigSelect, configs);
        populateSelect(genConfigSelect, configs);
        populateSelect(hyperBaseConfig, configs);
    } catch (error) {
        console.warn('无法加载训练配置', error);
    }
}

async function loadDatasets() {
    try {
        const datasets = await api.getDatasets();
        if (datasets.length === 0) return;
        currentDatasets = datasets;

        datasetSelect.innerHTML = '<option value="">使用配置文件默认</option>';
        datasets.forEach(ds => {
            const option = document.createElement('option');
            option.value = ds.path;
            option.textContent = `${ds.name} (${ds.n_trajectories}条 × ${ds.points_per_trajectory}点, ${ds.created_at})`;
            datasetSelect.appendChild(option);
        });
    } catch (error) {
        console.warn('无法加载数据集列表', error);
    }
}

async function loadCheckpoints() {
    try {
        const checkpoints = await api.getTrainingCheckpoints();
        currentCheckpoints = checkpoints;
        checkpointSelect.innerHTML = '<option value="">\u4e0d\u6062\u590d\uff0c\u4ece\u5934\u8bad\u7ec3</option>';
        checkpoints.forEach(checkpoint => {
            const option = document.createElement('option');
            option.value = checkpoint.path;
            const step = checkpoint.step ? `step ${checkpoint.step}` : checkpoint.name;
            option.textContent = `${checkpoint.experiment_id} / ${checkpoint.name} (${step})`;
            checkpointSelect.appendChild(option);
        });
    } catch (error) {
        console.warn('\u65e0\u6cd5\u52a0\u8f7d checkpoint \u5217\u8868', error);
    }
}

async function loadModels() {
    try {
        const result = await api.getModels();
        currentModels = result.models || [];
        modelSelect.innerHTML = '<option value="">\u8bf7\u9009\u62e9\u6a21\u578b...</option>';
        currentModels.forEach(model => {
            const option = document.createElement('option');
            option.value = `${model.experiment_id}::${model.model_name}`;
            option.dataset.experimentId = model.experiment_id;
            option.dataset.modelName = model.model_name;
            option.textContent = `${model.experiment_id} / ${model.model_name}`;
            modelSelect.appendChild(option);
        });
        if (currentExperiment) {
            selectDefaultModelForExperiment(currentExperiment);
        }
    } catch (error) {
        console.warn('\u65e0\u6cd5\u52a0\u8f7d\u6a21\u578b\u5217\u8868', error);
    }
}

function selectDefaultModelForExperiment(expId) {
    if (!modelSelect || !expId) return;
    const options = Array.from(modelSelect.options);
    const exactBest = options.find(option => option.dataset.experimentId === expId && option.dataset.modelName === 'best_model.pt');
    const sameExperiment = options.find(option => option.dataset.experimentId === expId);
    const target = exactBest || sameExperiment;
    if (target) {
        modelSelect.value = target.value;
    }
}

function getSelectedModelName() {
    const option = modelSelect.options[modelSelect.selectedIndex];
    if (!option || !option.dataset.modelName) {
        return 'best_model.pt';
    }
    return option.dataset.modelName;
}

function getSelectedModelExperimentId() {
    const option = modelSelect.options[modelSelect.selectedIndex];
    return option?.dataset?.experimentId || currentExperiment;
}

function updateSelectedModelStatus() {
    const option = modelSelect.options[modelSelect.selectedIndex];
    if (!option || !option.dataset.modelName) return;
    if (option.dataset.experimentId && option.dataset.experimentId !== currentExperiment) {
        experimentSelect.value = option.dataset.experimentId;
        loadExperiment(option.dataset.experimentId);
    }
    updateStatus(`\u5df2\u9009\u62e9\u6a21\u578b\uff1a${option.textContent}`);
}


function getNestedValue(source, path) {
    return path.split('.').reduce((value, key) => value && value[key], source);
}

function setNestedValue(target, path, value) {
    const keys = path.split('.');
    let cursor = target;
    keys.slice(0, -1).forEach(key => {
        if (!cursor[key]) cursor[key] = {};
        cursor = cursor[key];
    });
    cursor[keys[keys.length - 1]] = value;
}

function castHyperValue(value, field) {
    if (field.type === 'number') {
        return value === '' ? null : Number(value);
    }
    if (field.path === 'output.save_visualizations') {
        return value === 'true';
    }
    return value;
}

function cloneConfig(config) {
    return JSON.parse(JSON.stringify(config || {}));
}

function captureActiveHyperInputs() {
    if (!currentHyperValues) return;
    HYPERPARAM_FIELDS
        .filter(field => field.group === activeHyperTab)
        .forEach(field => {
            const input = hyperparamModal.querySelector(`[data-path="${field.path}"]`);
            if (input) {
                setNestedValue(currentHyperValues, field.path, castHyperValue(input.value, field));
            }
        });
}

function getSelectedDataset() {
    const selectedPath = datasetSelect.value;
    if (!selectedPath) return null;
    return currentDatasets.find(dataset => dataset.path === selectedPath) || { path: selectedPath };
}

function normalizeDatasetPath(path) {
    return String(path || '').replace(/\\/g, '/').replace(/\/+$/, '');
}

function applySelectedDatasetToHyperValues() {
    if (!currentHyperValues) return;
    const dataset = getSelectedDataset();
    if (!dataset) return;

    const datasetDir = normalizeDatasetPath(dataset.path);
    setNestedValue(currentHyperValues, 'data.dataset_dir', datasetDir);
    setNestedValue(currentHyperValues, 'data.train_path', `${datasetDir}/train.json`);
    setNestedValue(currentHyperValues, 'data.val_path', `${datasetDir}/val.json`);
    setNestedValue(currentHyperValues, 'data.test_path', `${datasetDir}/test.json`);
}

function openHyperparamModal() {
    hyperBaseConfig.value = trainingConfigSelect.value || 'configs/demo_config.yaml';
    hyperparamModal.classList.add('active');
    loadSelectedHyperConfig();
}

function closeHyperparamModal() {
    hyperparamModal.classList.remove('active');
}

async function loadSelectedHyperConfig() {
    try {
        currentHyperConfig = await api.getTrainingConfig(hyperBaseConfig.value || 'configs/demo_config.yaml');
        currentHyperValues = cloneConfig(currentHyperConfig);
        applySelectedDatasetToHyperValues();
        renderHyperparamFields();
        updateStatus('\u5df2\u52a0\u8f7d\u8d85\u53c2\u6570\u914d\u7f6e');
    } catch (error) {
        updateStatus(`\u52a0\u8f7d\u8d85\u53c2\u6570\u5931\u8d25\uff1a${error.message}`);
    }
}

function renderHyperparamFields() {
    if (!currentHyperConfig) {
        hyperparamFields.innerHTML = '';
        return;
    }

    hyperparamFields.innerHTML = '';
    HYPERPARAM_FIELDS
        .filter(field => field.group === activeHyperTab)
        .forEach(field => {
            const wrapper = document.createElement('div');
            wrapper.className = 'hyper-field';

            const label = document.createElement('label');
            label.textContent = field.label;
            wrapper.appendChild(label);

            let input;
            if (field.type === 'select') {
                input = document.createElement('select');
                field.options.forEach(optionValue => {
                    const option = document.createElement('option');
                    option.value = optionValue;
                    option.textContent = optionValue;
                    input.appendChild(option);
                });
            } else {
                input = document.createElement('input');
                input.type = field.type;
                if (field.step) input.step = field.step;
            }

            const value = getNestedValue(currentHyperValues, field.path);
            input.value = value === undefined || value === null ? '' : String(value);
            input.dataset.path = field.path;
            wrapper.appendChild(input);
            hyperparamFields.appendChild(wrapper);
        });
}

async function saveHyperparamConfig() {
    if (!currentHyperConfig) return;
    captureActiveHyperInputs();
    applySelectedDatasetToHyperValues();

    try {
        btnSaveHyperparams.disabled = true;
        btnSaveHyperparams.textContent = '\u6b63\u5728\u4fdd\u5b58...';
        const saved = await api.saveTrainingConfig({
            base_config_path: hyperBaseConfig.value || 'configs/demo_config.yaml',
            values: currentHyperValues
        });
        await loadTrainingConfigs();
        trainingConfigSelect.value = saved.path;
        genConfigSelect.value = saved.path;
        hyperBaseConfig.value = saved.path;
        updateStatus(`\u5df2\u4fdd\u5b58\u65b0\u914d\u7f6e\uff1a${saved.name}`);
        closeHyperparamModal();
    } catch (error) {
        updateStatus(`\u4fdd\u5b58\u914d\u7f6e\u5931\u8d25\uff1a${error.message}`);
    } finally {
        btnSaveHyperparams.disabled = false;
        btnSaveHyperparams.textContent = '\u4fdd\u5b58\u4e3a\u65b0\u914d\u7f6e';
    }
}

function updatePredictButtonLabel() {
    if (!btnPredict) return;
    btnPredict.textContent = predictionMode === 'load'
        ? '重新预测当前样本'
        : '预测绘制轨迹';
}

function switchTab(tabName) {
    // Update tabs
    document.querySelectorAll('.tab').forEach(tab => {
        tab.classList.toggle('active', tab.dataset.tab === tabName);
    });
    
    // Update panels
    document.querySelectorAll('.tab-panel').forEach(panel => {
        panel.classList.toggle('active', panel.id === `tab-${tabName}`);
    });
}

function showLoading(show) {
    loadingEl.classList.toggle('active', show);
}

function updateStatus(message) {
    statusBar.textContent = message;
}


async function loadExperiments() {
    try {
        showLoading(true);
        updateStatus('\u6b63\u5728\u52a0\u8f7d\u9879\u76ee...');
        const experiments = await api.getExperiments();

        experimentSelect.innerHTML = '<option value="">\u8bf7\u9009\u62e9\u9879\u76ee...</option>';
        statsExperimentSelect.innerHTML = '<option value="">\u8bf7\u9009\u62e9\u7edf\u8ba1\u9879\u76ee...</option>';
        experiments.forEach(exp => {
            const option = document.createElement('option');
            option.value = exp.id;
            option.textContent = exp.name;
            experimentSelect.appendChild(option);

            const statsOption = document.createElement('option');
            statsOption.value = exp.id;
            statsOption.textContent = exp.name;
            statsExperimentSelect.appendChild(statsOption);
        });

        updateStatus(`\u5df2\u52a0\u8f7d ${experiments.length} \u4e2a\u9879\u76ee`);
        if (experiments.length > 0) {
            experimentSelect.value = experiments[0].id;
            statsExperimentSelect.value = experiments[0].id;
            selectDefaultModelForExperiment(experiments[0].id);
            loadExperiment(experiments[0].id);
            loadStatistics(experiments[0].id);
        }
    } catch (error) {
        updateStatus(`\u52a0\u8f7d\u9879\u76ee\u5931\u8d25\uff1a${error.message}`);
        console.error(error);
    } finally {
        showLoading(false);
    }
}

async function loadExperiment(expId) {
    try {
        showLoading(true);
        updateStatus(`\u6b63\u5728\u52a0\u8f7d\u9879\u76ee ${expId}...`);
        currentExperiment = expId;
        selectedSampleIndex = null;
        trajectoryMap.clearAll();

        try {
            currentSamples = await api.getExperimentSamples(expId);
            renderSampleList();
        } catch {
            currentSamples = [];
            sampleList.innerHTML = '<div style="color: #888; padding: 10px;">\u6682\u65e0\u53ef\u7528\u6837\u672c</div>';
        }

        updateStatus(`\u5df2\u52a0\u8f7d\u9879\u76ee\uff1a${expId}`);
    } catch (error) {
        updateStatus(`\u52a0\u8f7d\u9879\u76ee\u5931\u8d25\uff1a${error.message}`);
        console.error(error);
    } finally {
        showLoading(false);
    }
}

function renderSampleList() {
    sampleList.innerHTML = '';
    
    if (currentSamples.length === 0) {
        sampleList.innerHTML = '<div style="color: #888; padding: 10px;">暂无可用样本</div>';
        return;
    }
    
    currentSamples.forEach((sample, index) => {
        const item = document.createElement('div');
        item.className = 'sample-item';
        if (index === selectedSampleIndex) {
            item.classList.add('selected');
        }
        
        const frechet = sample.metrics?.frechet_distance_m;
        const endpointErr = sample.metrics?.endpoint_error_m;
        
        item.innerHTML = `
            <div class="sample-id">样本 #${sample.sample_id + 1}</div>
            <div class="sample-metrics">
                <span>弗雷歇距离：${frechet ? frechet.toFixed(1) + 'm' : '无'}</span>
                <span>终点误差：${endpointErr ? endpointErr.toFixed(1) + 'm' : '无'}</span>
            </div>
        `;
        
        item.addEventListener('click', () => selectSample(index));
        sampleList.appendChild(item);
    });
}

function selectSample(index) {
    selectedSampleIndex = index;
    renderSampleList();
    
    const sample = currentSamples[index];
    trajectoryMap.displaySample(sample);
    updatePredictButtonLabel();
    updateStatus(`已选择样本 #${sample.sample_id + 1}，点击按钮可使用该样本上下文重新生成预测`);
}

async function runTestInferenceSamples() {
    if (!currentExperiment) {
        updateStatus('\u8bf7\u5148\u9009\u62e9\u4e00\u4e2a\u5b9e\u9a8c');
        return;
    }

    const sampleCount = parseInt(document.getElementById('test-sample-count').value, 10) || 10;
    const startIndex = parseInt(document.getElementById('test-start-index').value, 10) || 0;
    const numCells = parseInt(document.getElementById('predict-num-cells').value, 10) || 2;

    try {
        showLoading(true);
        btnTestInference.disabled = true;
        updateStatus('\u6b63\u5728\u4ece\u6d4b\u8bd5\u96c6\u5b9e\u65f6\u751f\u6210\u9884\u6d4b\u6837\u672c...');

const result = await api.runTestInference(getSelectedModelExperimentId(), {
            model_name: getSelectedModelName(),
            sample_count: sampleCount,
            start_index: startIndex,
            num_cells: numCells,
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            neighbor_radius: null
        });

        currentSamples = result.samples || [];
        selectedSampleIndex = null;
        renderSampleList();

        if (currentSamples.length > 0) {
            selectSample(0);
        }

        updateStatus(
            `\u5df2\u4ece\u6d4b\u8bd5\u96c6\u751f\u6210 ${result.sample_count} \u4e2a\u6837\u672c\uff0c` +
            `\u6d4b\u8bd5\u96c6\u603b\u6570 ${result.total_test_samples}\uff0c\u8d77\u59cb\u5e8f\u53f7 ${result.start_index}`
        );
    } catch (error) {
        updateStatus(`\u9519\u8bef\uff1a${error.message}`);
        console.error(error);
    } finally {
        btnTestInference.disabled = false;
        showLoading(false);
    }
}

async function runPrediction() {
    if (!currentExperiment) {
        updateStatus('请先选择一个实验');
        return;
    }
    
    let contextCoords = null;
    let contextH3Boundaries = null;
    let contextPathH3Boundaries = null;
    let numCells = 2;
    
    if (predictionMode === 'load') {
        // Use current sample's context
        if (selectedSampleIndex === null) {
            updateStatus('请先选择一个样本');
            return;
        }
        const sample = currentSamples[selectedSampleIndex];
        contextCoords = sample.context_coords;
        contextH3Boundaries = sample.context_h3_boundaries;
        contextPathH3Boundaries = sample.context_path_h3_boundaries;
        numCells = parseInt(document.getElementById('predict-num-cells').value) || 2;
    } else {
        // Use drawn points
        contextCoords = trajectoryMap.getDrawnPoints();
        if (contextCoords.length < 2) {
            updateStatus('请至少在地图上绘制2个点');
            return;
        }
        numCells = parseInt(document.getElementById('draw-predict-num-cells').value) || 2;
    }
    
    try {
        showLoading(true);
        updateStatus('正在执行预测...');
        
        const result = await api.predict({
            experiment_id: getSelectedModelExperimentId(),
            model_name: getSelectedModelName(),
            context_coords: contextCoords,
            num_cells: numCells,
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            neighbor_radius: null
        });
        
        // Display new prediction
        trajectoryMap.displayNewPrediction(
            contextCoords,
            result.predicted_coords,
            contextH3Boundaries,
            result.predicted_h3_boundaries,
            contextPathH3Boundaries,
            result.predicted_path_h3_boundaries
        );
        updateStatus(`预测完成：${result.predicted_coords.length} 个点`);
    } catch (error) {
        updateStatus(`错误：${error.message}`);
        console.error(error);
    } finally {
        showLoading(false);
    }
}

async function generateData() {
    const request = {
        config_path: genConfigSelect.value || 'configs/demo_config.yaml',
        n_trajectories: genNTrajectories.value ? parseInt(genNTrajectories.value, 10) : null,
        points_per_trajectory: genPointsPerTraj.value ? parseInt(genPointsPerTraj.value, 10) : null,
        seed: null
    };

    try {
        btnGenerateData.disabled = true;
        btnGenerateData.textContent = '正在生成...';
        genResult.style.display = 'block';
        genResult.innerHTML = '<span style="color: #4fc3f7;">正在生成模拟数据并切分 train/val/test...</span>';
        updateStatus('正在生成数据...');

        const result = await api.generateSplits(request);

        if (result.status === 'completed') {
            genResult.innerHTML = `
                <div style="color: #66bb6a; font-weight: 600; margin-bottom: 8px;">数据生成完成</div>
                <div style="color: #cfd8dc;">
                    <div>train: <strong>${result.train_count}</strong> 条轨迹</div>
                    <div>val:   <strong>${result.val_count}</strong> 条轨迹</div>
                    <div>test:  <strong>${result.test_count}</strong> 条轨迹</div>
                    <div style="margin-top: 4px; font-size: 0.8rem; color: #888;">输出目录: ${result.output_dir}</div>
                </div>
            `;
            updateStatus(result.message);
        } else {
            genResult.innerHTML = `
                <div style="color: #ef5350; font-weight: 600; margin-bottom: 4px;">数据生成失败</div>
                <div style="color: #cfd8dc; font-size: 0.82rem;">${result.message}</div>
            `;
            updateStatus('数据生成失败');
        }
    } catch (error) {
        genResult.style.display = 'block';
        genResult.innerHTML = `
            <div style="color: #ef5350; font-weight: 600; margin-bottom: 4px;">请求错误</div>
            <div style="color: #cfd8dc; font-size: 0.82rem;">${error.message}</div>
        `;
        updateStatus(`错误：${error.message}`);
    } finally {
        btnGenerateData.disabled = false;
        btnGenerateData.textContent = '生成数据';
    }
}

async function loadStatistics(expId) {
    if (!expId) {
        updateStatus('\u8bf7\u5148\u9009\u62e9\u7edf\u8ba1\u9879\u76ee');
        return;
    }
    try {
        statsSummary.textContent = '\u6b63\u5728\u8bfb\u53d6 log \u6307\u6807...';
        const metrics = await api.getExperimentMetrics(expId);
        metricsCharts.updateMetrics(metrics);
        const trainCount = (metrics.training_steps || []).length;
        const valCount = (metrics.validation || []).length;
        const lastTrain = (metrics.training_steps || [])[trainCount - 1];
        const lastVal = (metrics.validation || [])[valCount - 1];
        const parts = [
            `\u9879\u76ee\uff1a${expId}`,
            `\u8bad\u7ec3\u70b9\uff1a${trainCount}`,
            `\u9a8c\u8bc1\u70b9\uff1a${valCount}`,
        ];
        if (lastTrain) parts.push(`\u6700\u540e loss\uff1a${lastTrain.loss.toFixed(4)}`);
        if (lastVal) parts.push(`\u6700\u540e val loss\uff1a${lastVal.loss.toFixed(4)}`);
        statsSummary.textContent = parts.join('  |  ');
        updateStatus(`\u5df2\u8bfb\u53d6 ${expId} \u7684 log \u7edf\u8ba1`);
    } catch (error) {
        metricsCharts.clear();
        statsSummary.textContent = `\u8bfb\u53d6\u5931\u8d25\uff1a${error.message}`;
        updateStatus(`\u7edf\u8ba1\u5931\u8d25\uff1a${error.message}`);
    }
}

async function restoreRunningTraining() {
    try {
        const runs = await api.getTrainingRuns();
        const running = runs.filter(r => ['running', 'queued'].includes(r.status));
        if (running.length === 0) return;

        const run = running[0];
        currentTrainingRunId = run.id;
        renderTrainingRun(run);
        btnStartTraining.disabled = true;
        btnResumeTraining.disabled = true;
        btnStopTraining.disabled = run.status === 'running';
        startTrainingPolling();
        updateStatus(`已恢复训练：${run.experiment_name}`);
    } catch (error) {
        console.warn('无法恢复训练状态', error);
    }
}

async function startTraining(resume = false) {
    if (resume && !checkpointSelect.value) {
        updateStatus('\u8bf7\u5148\u9009\u62e9\u8981\u6062\u590d\u7684 checkpoint');
        return;
    }
    const request = {
        config_path: trainingConfigSelect.value || 'configs/demo_config.yaml',
        experiment_name: trainingExpName.value.trim() || null,
        seed: trainingSeed.value ? parseInt(trainingSeed.value, 10) : null,
        num_steps: trainingSteps.value ? parseInt(trainingSteps.value, 10) : null,
        dataset_dir: datasetSelect.value || null,
        resume_checkpoint: resume ? checkpointSelect.value : null
    };

    try {
        btnStartTraining.disabled = true;
        btnResumeTraining.disabled = true;
        btnStopTraining.disabled = false;
        liveTrainingHistory = [];
        liveTrainingChart.clear();
        const run = await api.startTrainingRun(request);
        currentTrainingRunId = run.id;
        renderTrainingRun(run);
        startTrainingPolling();
        updateStatus(`训练已启动：${run.experiment_name}`);
    } catch (error) {
        btnStartTraining.disabled = false;
        btnResumeTraining.disabled = false;
        btnStopTraining.disabled = true;
        updateStatus(`训练错误：${error.message}`);
    }
}

async function stopTraining() {
    if (!currentTrainingRunId) return;
    try {
        const run = await api.stopTrainingRun(currentTrainingRunId);
        renderTrainingRun(run);
        updateStatus(`正在停止训练：${run.experiment_name}`);
    } catch (error) {
        updateStatus(`停止失败：${error.message}`);
    }
}

function startTrainingPolling() {
    if (trainingPollTimer) {
        clearInterval(trainingPollTimer);
    }
    trainingPollTimer = setInterval(refreshTrainingRun, 1500);
    refreshTrainingRun();
}

async function refreshTrainingRun() {
    if (!currentTrainingRunId) return;
    try {
        const run = await api.getTrainingRun(currentTrainingRunId);
        renderTrainingRun(run);
        if (['completed', 'failed', 'stopped'].includes(run.status)) {
            clearInterval(trainingPollTimer);
            trainingPollTimer = null;
            btnStartTraining.disabled = false;
            btnResumeTraining.disabled = false;
            btnStopTraining.disabled = true;
            loadExperiments();
            loadCheckpoints();
        }
    } catch (error) {
    }
}

function getTrainingStatusLabel(status) {
    const labels = {
        queued: '排队中',
        running: '运行中',
        stopping: '停止中',
        stopped: '已停止',
        completed: '已完成',
        failed: '失败'
    };
    return labels[status] || status || '-';
}

function renderTrainingRun(run) {
    const progress = run.progress || {};
    const step = progress.step;
    const total = progress.total_steps;
    const percent = typeof progress.percent === 'number' ? progress.percent : 0;

    trainingStatus.textContent = getTrainingStatusLabel(run.status);
    trainingExpLabel.textContent = run.experiment_name || '-';
    trainingStepLabel.textContent = step && total ? `${step} / ${total}` : '-';
    trainingLossLabel.textContent = typeof progress.loss === 'number' ? progress.loss.toFixed(4) : '-';
    trainingProgressFill.style.width = `${Math.max(0, Math.min(100, percent))}%`;
    btnStopTraining.disabled = !['queued', 'running', 'stopping'].includes(run.status);
    btnResumeTraining.disabled = ['queued', 'running', 'stopping'].includes(run.status);
    liveTrainingChart.update(buildLiveTrainingHistory(progress));
}

function buildLiveTrainingHistory(progress) {
    if (Array.isArray(progress.history) && progress.history.length > 0) {
        liveTrainingHistory = progress.history;
        return liveTrainingHistory;
    }

    if (typeof progress.step === 'number' && typeof progress.loss === 'number') {
        const point = {
            type: 'train',
            step: progress.step,
            loss: progress.loss,
            learning_rate: typeof progress.learning_rate === 'number' ? progress.learning_rate : null,
            tokens_per_second: typeof progress.tokens_per_second === 'number' ? progress.tokens_per_second : null
        };
        const existingIndex = liveTrainingHistory.findIndex(item => item.type === 'train' && item.step === point.step);
        if (existingIndex >= 0) {
            liveTrainingHistory[existingIndex] = point;
        } else {
            liveTrainingHistory.push(point);
        }
    }

    return liveTrainingHistory;
}
