"""Data service for reading experiment data, samples, and metrics."""

import os
import json
import re
import yaml
from typing import List, Dict, Any, Optional
from pathlib import Path

# Add src to path for mixtraj imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from h3_utils import h3_cell_boundaries, h3_path_boundaries


class DataService:
    """Service for reading experiment data from the filesystem."""

    def __init__(self, outputs_dir: Optional[str] = None):
        if outputs_dir is None:
            self.outputs_dir = Path(__file__).resolve().parents[2] / "outputs"
        else:
            self.outputs_dir = Path(outputs_dir)

    def list_experiments(self) -> List[Dict[str, Any]]:
        """List all available experiments."""
        experiments = []
        
        if not self.outputs_dir.exists():
            return experiments
            
        for exp_dir in sorted(self.outputs_dir.iterdir()):
            if exp_dir.is_dir():
                exp_info = {
                    "id": exp_dir.name,
                    "name": exp_dir.name,
                    "timestamp": None,
                    "has_samples": (exp_dir / "inference_samples.json").exists(),
                    "has_metrics": False
                }
                
                # Check for metrics logs
                logs_dir = exp_dir / "logs"
                if logs_dir.exists():
                    for log_file in logs_dir.glob("metrics_*.json"):
                        exp_info["has_metrics"] = True
                        break
                
                # Try to get timestamp from config or directory
                config_file = exp_dir / "config.yaml"
                if config_file.exists():
                    try:
                        with open(config_file, "r", encoding="utf-8") as f:
                            config = yaml.safe_load(f)
                        if "seed" in config:
                            exp_info["name"] = f"{exp_dir.name} (seed={config['seed']})"
                    except:
                        pass
                
                experiments.append(exp_info)
                
        return experiments

    def get_experiment_config(self, exp_id: str) -> Optional[Dict[str, Any]]:
        """Get experiment configuration."""
        exp_dir = self.outputs_dir / exp_id
        config_file = exp_dir / "config.yaml"
        
        if not config_file.exists():
            return None
            
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception as e:
            print(f"Error reading config for {exp_id}: {e}")
            return None

    def get_experiment_detail(self, exp_id: str) -> Optional[Dict[str, Any]]:
        """Get full experiment details."""
        exp_dir = self.outputs_dir / exp_id
        
        if not exp_dir.exists():
            return None
            
        config = self.get_experiment_config(exp_id)
        if config is None:
            return None
            
        # Read final metrics
        final_metrics = None
        metrics_file = exp_dir / "final_metrics.json"
        if metrics_file.exists():
            try:
                with open(metrics_file, "r", encoding="utf-8") as f:
                    final_metrics = json.load(f)
            except:
                pass
                
        return {
            "id": exp_id,
            "name": exp_id,
            "config": config,
            "final_metrics": final_metrics
        }

    def get_experiment_samples(self, exp_id: str) -> Optional[List[Dict[str, Any]]]:
        """Get prediction samples for an experiment."""
        exp_dir = self.outputs_dir / exp_id
        samples_file = exp_dir / "inference_samples.json"
        
        if not samples_file.exists():
            return None
            
        try:
            with open(samples_file, "r", encoding="utf-8") as f:
                samples = json.load(f)
            for sample in samples:
                context_cells = sample.get("context_h3_cells", [])
                predicted_cells = sample.get("predicted_h3_cells", [])
                ground_truth_cells = sample.get("ground_truth_h3_cells", [])
                future_prefix = context_cells[-1:] if context_cells else []

                sample["context_h3_boundaries"] = h3_cell_boundaries(context_cells)
                sample["predicted_h3_boundaries"] = h3_cell_boundaries(predicted_cells)
                sample["ground_truth_h3_boundaries"] = h3_cell_boundaries(ground_truth_cells)
                sample["context_path_h3_boundaries"] = h3_path_boundaries(context_cells)
                sample["predicted_path_h3_boundaries"] = h3_path_boundaries(future_prefix + predicted_cells)
                sample["ground_truth_path_h3_boundaries"] = h3_path_boundaries(future_prefix + ground_truth_cells)
            return samples
        except Exception as e:
            print(f"Error reading samples for {exp_id}: {e}")
            return None

    def get_experiment_metrics(self, exp_id: str) -> Optional[Dict[str, Any]]:
        """Get training metrics for an experiment."""
        exp_dir = self.outputs_dir / exp_id
        logs_dir = exp_dir / "logs"
        
        if not logs_dir.exists():
            return None
            
        # Find metrics file
        metrics_files = sorted(logs_dir.glob("metrics_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not metrics_files:
            return self._parse_training_log_metrics(exp_id, logs_dir)
            
        try:
            with open(metrics_files[0], "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error reading metrics for {exp_id}: {e}")
            return self._parse_training_log_metrics(exp_id, logs_dir)

    def _parse_training_log_metrics(self, exp_id: str, logs_dir: Path) -> Optional[Dict[str, Any]]:
        """Fallback for unfinished runs that only have training_*.log."""
        log_files = sorted(logs_dir.glob("training_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not log_files:
            return None

        step_re = re.compile(
            r"Step\s+(?P<step>\d+)\s*/\s*(?P<total>\d+).*?"
            r"Loss:\s*(?P<loss>[0-9.eE+-]+).*?"
            r"LR:\s*(?P<lr>[0-9.eE+-]+).*?"
            r"Grad:\s*(?P<grad>[0-9.eE+-]+).*?"
            r"tok/s:\s*(?P<tokens>[0-9.eE+-]+)"
        )
        val_re = re.compile(
            r"Validation\s+@\s+Step\s+(?P<step>\d+).*?"
            r"Loss:\s*(?P<loss>[0-9.eE+-]+).*?"
            r"PPL:\s*(?P<ppl>[0-9.eE+-]+)"
        )

        training_steps = []
        validation = []
        total_steps = 0
        try:
            with open(log_files[0], "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    step_match = step_re.search(line)
                    if step_match:
                        total_steps = max(total_steps, int(step_match.group("total")))
                        training_steps.append(
                            {
                                "step": int(step_match.group("step")),
                                "loss": float(step_match.group("loss")),
                                "learning_rate": float(step_match.group("lr")),
                                "grad_norm": float(step_match.group("grad")),
                                "tokens_per_second": float(step_match.group("tokens")),
                            }
                        )
                        continue

                    val_match = val_re.search(line)
                    if val_match:
                        validation.append(
                            {
                                "step": int(val_match.group("step")),
                                "loss": float(val_match.group("loss")),
                                "perplexity": float(val_match.group("ppl")),
                            }
                        )
        except Exception as e:
            print(f"Error parsing training log for {exp_id}: {e}")
            return None

        if not training_steps and not validation:
            return None

        return {
            "experiment_name": exp_id,
            "total_steps": total_steps or (training_steps[-1]["step"] if training_steps else 0),
            "training_steps": training_steps,
            "validation": validation,
            "final_metrics": None,
        }

    def get_experiment_visualizations(self, exp_id: str) -> List[str]:
        """Get list of visualization images for an experiment."""
        exp_dir = self.outputs_dir / exp_id
        viz_dir = exp_dir / "visualizations"
        
        if not viz_dir.exists():
            return []
            
        visualizations = []
        for img_file in sorted(viz_dir.glob("*.png")):
            visualizations.append(str(img_file))
            
        return visualizations

    def list_datasets(self) -> List[Dict[str, Any]]:
        """List available datasets from data/datalist.json."""
        data_root = Path(__file__).parent.parent.parent / "data"
        datalist_path = data_root / "datalist.json"

        if not datalist_path.exists():
            return []

        try:
            with open(datalist_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
