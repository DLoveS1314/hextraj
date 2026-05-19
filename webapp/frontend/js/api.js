/**
 * API client for MixTRAJ backend
 */

const API_BASE = '/api';

class ApiClient {
    async request(endpoint, options = {}) {
        const url = `${API_BASE}${endpoint}`;
        const response = await fetch(url, {
            headers: {
                'Content-Type': 'application/json',
                ...options.headers
            },
            ...options
        });
        
        if (!response.ok) {
            const error = await response.json().catch(() => ({}));
            throw new Error(error.detail || `HTTP ${response.status}`);
        }
        
        return response.json();
    }
    
    async getExperiments() {
        return this.request('/experiments');
    }
    
    async getExperiment(expId) {
        return this.request(`/experiments/${expId}`);
    }
    
    async getExperimentSamples(expId) {
        return this.request(`/experiments/${expId}/samples`);
    }

    async runTestInference(expId, request) {
        return this.request(`/experiments/${expId}/test-inference`, {
            method: 'POST',
            body: JSON.stringify(request)
        });
    }
    
    async getExperimentMetrics(expId) {
        return this.request(`/experiments/${expId}/metrics`);
    }
    
    async getModels() {
        return this.request('/models');
    }

    async getTrainingConfigs() {
        return this.request('/training/configs');
    }

    async getTrainingConfig(path) {
        return this.request(`/training/config-detail?path=${encodeURIComponent(path)}`);
    }

    async saveTrainingConfig(request) {
        return this.request('/training/configs', {
            method: 'POST',
            body: JSON.stringify(request)
        });
    }

    async getDatasets() {
        return this.request('/datasets');
    }

    async generateSplits(request) {
        return this.request('/training/generate-splits', {
            method: 'POST',
            body: JSON.stringify(request)
        });
    }

    async getTrainingCheckpoints() {
        return this.request('/training/checkpoints');
    }

    async getTrainingRuns() {
        return this.request('/training/runs');
    }

    async startTrainingRun(request) {
        return this.request('/training/runs', {
            method: 'POST',
            body: JSON.stringify(request)
        });
    }

    async getTrainingRun(runId) {
        return this.request(`/training/runs/${runId}`);
    }

    async stopTrainingRun(runId) {
        return this.request(`/training/runs/${runId}/stop`, {
            method: 'POST'
        });
    }
    
    async predict(request) {
        return this.request('/predict', {
            method: 'POST',
            body: JSON.stringify(request)
        });
    }
}

const api = new ApiClient();
