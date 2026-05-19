"""Pipeline helpers shared by training and demo scripts."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from mixtraj.datasets import TrajectoryTokenDataset, tokenize_trajectories


@dataclass(frozen=True)
class ExperimentPaths:
    output_dir: str
    log_dir: str
    model_dir: str
    experiment_name: str


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_experiment_paths(output_cfg: Dict, seed: int) -> ExperimentPaths:
    experiment_name = output_cfg.get("experiment_name", "") or f"run_{seed}_{int(time.time())}"
    output_dir = os.path.join(os.path.abspath(output_cfg["dir"]), experiment_name)
    log_dir = os.path.join(output_dir, "logs")
    model_dir = os.path.join(output_dir, "models")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    return ExperimentPaths(output_dir=output_dir, log_dir=log_dir, model_dir=model_dir, experiment_name=experiment_name)


def save_config(cfg: Dict, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "config.yaml")
    try:
        import yaml

        with open(path, "w", encoding="utf-8") as file:
            yaml.safe_dump(cfg, file, default_flow_style=False, allow_unicode=True)
    except Exception:
        path = os.path.join(output_dir, "config.json")
        with open(path, "w", encoding="utf-8") as file:
            json.dump(cfg, file, indent=2, ensure_ascii=False)
    return path


def _point_to_lat_lon(point) -> Tuple[float, float]:
    if isinstance(point, dict):
        if "lat" in point and "lon" in point:
            return float(point["lat"]), float(point["lon"])
        if "latitude" in point and "longitude" in point:
            return float(point["latitude"]), float(point["longitude"])
    if isinstance(point, (list, tuple)) and len(point) >= 2:
        return float(point[0]), float(point[1])
    raise ValueError(f"Unsupported trajectory point format: {point!r}")


def _record_to_trajectory(record) -> List[Tuple[float, float]]:
    if isinstance(record, dict):
        if "coords" in record:
            return [_point_to_lat_lon(point) for point in record["coords"]]
        if "points" in record:
            return [_point_to_lat_lon(point) for point in record["points"]]
        if "trajectory" in record:
            return [_point_to_lat_lon(point) for point in record["trajectory"]]
    if isinstance(record, list):
        return [_point_to_lat_lon(point) for point in record]
    raise ValueError(f"Unsupported trajectory record format: {record!r}")


def load_trajectory_json(path: str) -> List[List[Tuple[float, float]]]:
    """Load trajectory JSON as a list of [(lat, lon), ...] trajectories."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Trajectory split file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    if isinstance(payload, dict):
        if "trajectories" in payload:
            records = payload["trajectories"]
        elif "coords" in payload or "points" in payload or "trajectory" in payload:
            records = [payload]
        else:
            raise ValueError(f"JSON file has no trajectories field: {path}")
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError(f"Unsupported trajectory JSON root in {path}")

    trajectories = [_record_to_trajectory(record) for record in records]
    return [trajectory for trajectory in trajectories if trajectory]


def build_dataset_from_trajectories(
    trajectories: Sequence[Sequence[Tuple[float, float]]],
    data_cfg: Dict,
    tokenizer,
    name: str,
) -> Tuple[TrajectoryTokenDataset, Dict]:
    all_token_ids, trajectory_metadata = tokenize_trajectories(trajectories, tokenizer)
    dataset = TrajectoryTokenDataset(
        all_token_ids,
        context_length=int(data_cfg["context_length"]),
        prediction_length=int(data_cfg["prediction_length"]),
        cell_token_length=int(data_cfg.get("cell_token_length", tokenizer.cell_token_length)),
        name=name,
    )
    summary = {
        "raw_trajectories": trajectories,
        "token_ids": all_token_ids,
        "trajectory_metadata": trajectory_metadata,
        "total_tokens": sum(len(token_ids) for token_ids in all_token_ids),
    }
    return dataset, summary


def build_presplit_datasets(data_cfg: Dict, tokenizer) -> Tuple[TrajectoryTokenDataset, TrajectoryTokenDataset, TrajectoryTokenDataset, Dict]:
    """Build train/validation/test datasets from pre-split trajectory JSON files."""
    required = ["train_path", "val_path", "test_path"]
    missing = [key for key in required if not data_cfg.get(key)]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Missing data split path(s): {joined}")

    split_specs = {
        "train": data_cfg["train_path"],
        "val": data_cfg["val_path"],
        "test": data_cfg["test_path"],
    }
    datasets = {}
    summaries = {}
    for split_name, split_path in split_specs.items():
        trajectories = load_trajectory_json(split_path)
        dataset, summary = build_dataset_from_trajectories(trajectories, data_cfg, tokenizer, split_name)
        datasets[split_name] = dataset
        summaries[split_name] = summary

    return datasets["train"], datasets["val"], datasets["test"], summaries


def save_dataset_metadata(summary: Dict, output_dir: str) -> str:
    path = os.path.join(output_dir, "dataset_trajectories.json")
    with open(path, "w", encoding="utf-8") as file:
        json.dump(summary["trajectory_metadata"], file, indent=2, ensure_ascii=False)
    return path


def save_split_dataset_metadata(split_summaries: Dict[str, Dict], output_dir: str) -> Dict[str, str]:
    paths = {}
    for split_name, summary in split_summaries.items():
        path = os.path.join(output_dir, f"{split_name}_trajectories.json")
        with open(path, "w", encoding="utf-8") as file:
            json.dump(summary["trajectory_metadata"], file, indent=2, ensure_ascii=False)
        paths[split_name] = path

    combined_path = os.path.join(output_dir, "dataset_trajectories.json")
    combined = []
    for split_name, summary in split_summaries.items():
        for record in summary["trajectory_metadata"]:
            item = dict(record)
            item["split"] = split_name
            combined.append(item)
    with open(combined_path, "w", encoding="utf-8") as file:
        json.dump(combined, file, indent=2, ensure_ascii=False)
    paths["all"] = combined_path
    return paths
