"""Pydantic schemas for API requests/responses."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class ExperimentInfo(BaseModel):
    """Basic experiment info."""
    id: str
    name: str
    timestamp: Optional[str] = None
    has_samples: bool = False
    has_metrics: bool = False


class ExperimentDetail(ExperimentInfo):
    """Full experiment detail."""
    config: Dict[str, Any]
    final_metrics: Optional[Dict[str, Any]] = None


class TrajectoryPoint(BaseModel):
    """A single trajectory point (lat, lon)."""
    lat: float
    lon: float


class PredictionSample(BaseModel):
    """A prediction sample with context, prediction, and ground truth."""
    sample_id: int
    context_coords: List[List[float]]
    predicted_coords: List[List[float]]
    ground_truth_coords: List[List[float]]
    context_h3_cells: List[str]
    predicted_h3_cells: List[str]
    ground_truth_h3_cells: List[str]
    context_h3_boundaries: Optional[List[List[List[float]]]] = None
    predicted_h3_boundaries: Optional[List[List[List[float]]]] = None
    ground_truth_h3_boundaries: Optional[List[List[List[float]]]] = None
    context_path_h3_boundaries: Optional[List[List[List[float]]]] = None
    predicted_path_h3_boundaries: Optional[List[List[List[float]]]] = None
    ground_truth_path_h3_boundaries: Optional[List[List[List[float]]]] = None
    metrics: Dict[str, float]


class TrainingStepMetrics(BaseModel):
    """Metrics for a single training step."""
    step: int
    loss: float
    learning_rate: float
    grad_norm: float
    tokens_per_second: float


class ValidationMetrics(BaseModel):
    """Validation metrics."""
    step: int
    loss: float
    perplexity: float


class TrainingMetrics(BaseModel):
    """Complete training metrics."""
    experiment_name: str
    total_steps: int
    training_steps: List[TrainingStepMetrics]
    validation: List[ValidationMetrics]
    final_metrics: Optional[Dict[str, Any]] = None


class PredictionRequest(BaseModel):
    """Request for trajectory prediction."""
    model_path: Optional[str] = None
    model_name: Optional[str] = None
    experiment_id: Optional[str] = None
    context_coords: List[List[float]]
    num_cells: int = 2
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 1.0
    neighbor_radius: Optional[int] = None


class PredictionResponse(BaseModel):
    """Response for trajectory prediction."""
    predicted_coords: List[List[float]]
    predicted_h3_cells: List[str]
    predicted_h3_boundaries: Optional[List[List[List[float]]]] = None
    predicted_path_h3_boundaries: Optional[List[List[List[float]]]] = None


class TestInferenceRequest(BaseModel):
    """Request for on-demand inference over the experiment test split."""
    model_name: Optional[str] = None
    sample_count: int = Field(default=10, ge=1, le=200)
    start_index: int = Field(default=0, ge=0)
    num_cells: int = Field(default=2, ge=1, le=20)
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 1.0
    neighbor_radius: Optional[int] = None


class TestInferenceResponse(BaseModel):
    """On-demand test split inference results."""
    total_test_samples: int
    start_index: int
    sample_count: int
    metrics: Dict[str, Any]
    samples: List[PredictionSample]


class TrainingConfigInfo(BaseModel):
    """Config file available for a web-launched training run."""
    name: str
    path: str


class TrainingConfigSaveRequest(BaseModel):
    """Request to save a derived training config."""
    base_config_path: str = "configs/demo_config.yaml"
    values: Dict[str, Any] = Field(default_factory=dict)


class TrainingConfigSaveResponse(BaseModel):
    """Response for a saved derived training config."""
    name: str
    path: str
    changed_keys: List[str]


class CheckpointInfo(BaseModel):
    """A checkpoint available for resuming training."""
    experiment_id: str
    name: str
    path: str
    step: Optional[int] = None
    modified_at: Optional[str] = None


class GenerateSplitsRequest(BaseModel):
    """Request to generate synthetic data splits."""
    config_path: Optional[str] = "configs/demo_config.yaml"
    n_trajectories: Optional[int] = None
    points_per_trajectory: Optional[int] = None
    seed: Optional[int] = None


class GenerateSplitsResponse(BaseModel):
    """Response for generated splits."""
    status: str
    output_dir: str
    train_count: int
    val_count: int
    test_count: int
    message: str


class TrainingRunRequest(BaseModel):
    """Request to launch a training run."""
    config_path: Optional[str] = "configs/demo_config.yaml"
    experiment_name: Optional[str] = None
    seed: Optional[int] = None
    num_steps: Optional[int] = None
    dataset_dir: Optional[str] = None
    resume_checkpoint: Optional[str] = None


class TrainingRunStatus(BaseModel):
    """Status snapshot for a training run."""
    id: str
    status: str
    pid: Optional[int] = None
    returncode: Optional[int] = None
    experiment_name: str
    config_path: str
    output_dir: Optional[str] = None
    started_at: str
    ended_at: Optional[str] = None
    progress: Dict[str, Any] = Field(default_factory=dict)
    command: str
    log: Optional[List[str]] = None
