"""FastAPI backend for MixTRAJ web application."""

import os
import sys
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

# Add backend dir to path
sys.path.insert(0, str(Path(__file__).parent))

from schemas import (
    ExperimentInfo,
    ExperimentDetail,
    PredictionSample,
    TrainingMetrics,
    PredictionRequest,
    PredictionResponse,
    TestInferenceRequest,
    TestInferenceResponse,
    TrainingConfigInfo,
    GenerateSplitsRequest,
    GenerateSplitsResponse,
    TrainingConfigSaveRequest,
    TrainingConfigSaveResponse,
    CheckpointInfo,
    TrainingRunRequest,
    TrainingRunStatus
)
from data_service import DataService
from model_manager import ModelManager
from training_service import TrainingService


app = FastAPI(title="MixTRAJ Web App", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
data_service = DataService()
model_manager = ModelManager()
training_service = TrainingService()


@app.get("/api/")
async def root():
    """Root endpoint - API info."""
    return {
        "name": "MixTRAJ Web App",
        "version": "1.0.0",
        "endpoints": {
            "experiments": "/api/experiments",
            "models": "/api/models"
        }
    }


@app.get("/api/experiments", response_model=list[ExperimentInfo])
async def list_experiments():
    """List all available experiments."""
    return data_service.list_experiments()


@app.get("/api/experiments/{exp_id}", response_model=ExperimentDetail)
async def get_experiment(exp_id: str):
    """Get experiment details."""
    detail = data_service.get_experiment_detail(exp_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return detail


@app.get("/api/experiments/{exp_id}/samples", response_model=list[PredictionSample])
async def get_experiment_samples(exp_id: str):
    """Get prediction samples for an experiment."""
    samples = data_service.get_experiment_samples(exp_id)
    if samples is None:
        raise HTTPException(status_code=404, detail="Samples not found")
    return samples


@app.get("/api/experiments/{exp_id}/metrics", response_model=TrainingMetrics)
async def get_experiment_metrics(exp_id: str):
    """Get training metrics for an experiment."""
    metrics = data_service.get_experiment_metrics(exp_id)
    if metrics is None:
        raise HTTPException(status_code=404, detail="Metrics not found")
    return metrics


@app.get("/api/experiments/{exp_id}/visualizations")
async def get_experiment_visualizations(exp_id: str):
    """Get list of visualization images."""
    visualizations = data_service.get_experiment_visualizations(exp_id)
    return {"visualizations": visualizations}


@app.get("/api/models")
async def list_models():
    """List all available trained models."""
    return {"models": model_manager.list_available_models()}


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Perform trajectory prediction."""
    # Determine which experiment/model to use
    exp_id = request.experiment_id
    if exp_id is None:
        # Try to find first experiment with model
        models = model_manager.list_available_models()
        if not models:
            raise HTTPException(status_code=400, detail="No models available")
        exp_id = models[0]["experiment_id"]
    
    # Load model
    model_name = request.model_name or (Path(request.model_path).name if request.model_path else "best_model.pt")
    model, tokenizer = model_manager.load_model_from_experiment(exp_id, model_name=model_name)
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Failed to load model")
    
    # Perform prediction
    result = model_manager.predict(
        context_coords=request.context_coords,
        model=model,
        tokenizer=tokenizer,
        num_cells=request.num_cells,
        temperature=request.temperature,
        top_k=request.top_k,
        top_p=request.top_p,
        neighbor_radius=request.neighbor_radius
    )
    
    return PredictionResponse(**result)


@app.post("/api/experiments/{exp_id}/test-inference", response_model=TestInferenceResponse)
async def run_test_inference(exp_id: str, request: TestInferenceRequest):
    """Run fresh model inference on a slice of the experiment test split."""
    try:
        result = model_manager.predict_test_samples(
            exp_id=exp_id,
            model_name=request.model_name or "best_model.pt",
            sample_count=request.sample_count,
            start_index=request.start_index,
            num_cells=request.num_cells,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            neighbor_radius=request.neighbor_radius,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return TestInferenceResponse(**result)


@app.get("/api/training/configs", response_model=list[TrainingConfigInfo])
async def list_training_configs():
    """List config files that can be used for training."""
    return training_service.list_configs()


@app.get("/api/training/config-detail")
async def get_training_config(path: str):
    """Load one training config file."""
    try:
        return training_service.load_config_file(path)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/training/configs", response_model=TrainingConfigSaveResponse)
async def save_training_config(request: TrainingConfigSaveRequest):
    """Save a derived training config under configs/."""
    try:
        return training_service.save_config_variant(
            base_config_path=request.base_config_path,
            values=request.values,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/datasets")
async def list_datasets():
    """List available datasets from datalist.json."""
    return data_service.list_datasets()


@app.get("/api/training/checkpoints", response_model=list[CheckpointInfo])
async def list_training_checkpoints():
    """List checkpoints that can be used to resume training."""
    return training_service.list_checkpoints()


@app.get("/api/training/runs", response_model=list[TrainingRunStatus])
async def list_training_runs():
    """List training runs launched from this web server process."""
    return training_service.list_runs()


@app.post("/api/training/generate-splits", response_model=GenerateSplitsResponse)
async def generate_training_splits(request: GenerateSplitsRequest):
    """Generate synthetic data splits (train/val/test) from config."""
    try:
        return training_service.generate_splits(
            config_path=request.config_path,
            n_trajectories=request.n_trajectories,
            points_per_trajectory=request.points_per_trajectory,
            seed=request.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/training/runs", response_model=TrainingRunStatus)
async def start_training_run(request: TrainingRunRequest):
    """Start a background training run."""
    try:
        return training_service.start_run(
            config_path=request.config_path,
            experiment_name=request.experiment_name,
            seed=request.seed,
            num_steps=request.num_steps,
            dataset_dir=request.dataset_dir,
            resume_checkpoint=request.resume_checkpoint,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/training/runs/{run_id}", response_model=TrainingRunStatus)
async def get_training_run(run_id: str):
    """Get a training run status snapshot."""
    run = training_service.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Training run not found")
    return run


@app.post("/api/training/runs/{run_id}/stop", response_model=TrainingRunStatus)
async def stop_training_run(run_id: str):
    """Stop a running training process."""
    run = training_service.stop_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Training run not found")
    return run


# Serve frontend
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")
    
    @app.get("/")
    async def serve_frontend():
        """Serve the frontend application."""
        return FileResponse(str(frontend_dir / "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
