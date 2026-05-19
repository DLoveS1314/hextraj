"""Visualization orchestration helpers."""

from __future__ import annotations

import importlib.util
import os


def generate_training_visualizations(
    script_dir: str,
    log_dir: str,
    samples_path: str,
    output_dir: str,
    experiment_name: str,
) -> str:
    """Run the plotting script used by the training pipeline."""
    viz_script = os.path.join(script_dir, "run_visualization.py")
    spec = importlib.util.spec_from_file_location("run_visualization", viz_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import visualization script: {viz_script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    viz_dir = os.path.join(output_dir, "visualizations")
    module.generate_all_plots(
        metrics_log_dir=log_dir,
        samples_path=samples_path,
        output_dir=viz_dir,
        experiment_name=experiment_name,
    )
    return viz_dir
