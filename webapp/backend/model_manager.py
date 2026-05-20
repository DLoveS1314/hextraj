"""Model manager for loading models and performing inference."""

import os
import sys
import torch
import yaml
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from collections import OrderedDict
from torch.utils.data import DataLoader, Subset

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from mixtraj.h3_tokenizer import H3Tokenizer
from mixtraj.models import build_model
from mixtraj.generation import constrained_generate, run_inference
from mixtraj.datasets import TrajectoryTokenDataset
from mixtraj.pipeline import build_dataset_from_trajectories, load_trajectory_json
from mixtraj.dataloader import collate_token_batch
from h3_utils import h3_cell_boundaries, h3_path_boundaries


class ModelManager:
    """Manager for loading models and performing trajectory prediction."""

    def __init__(self):
        self._model_cache = OrderedDict()
        self._tokenizer_cache = {}
        self._max_cache_size = 2
        self.outputs_dir = Path(__file__).resolve().parents[2] / "outputs"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def list_available_models(self) -> List[Dict[str, Any]]:
        """List all available trained models from experiments."""
        models = []
        
        if not self.outputs_dir.exists():
            return models
            
        for exp_dir in sorted(self.outputs_dir.iterdir()):
            if exp_dir.is_dir():
                models_dir = exp_dir / "models"
                if models_dir.exists():
                    for model_file in sorted(models_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
                        models.append({
                            "experiment_id": exp_dir.name,
                            "model_path": str(model_file),
                            "relative_path": str(model_file.relative_to(self.outputs_dir.parent)),
                            "model_name": model_file.name,
                            "modified_at": model_file.stat().st_mtime,
                        })
                        
        return models

    def _load_experiment_config(self, exp_id: str) -> Optional[Dict[str, Any]]:
        """Load experiment config from outputs directory."""
        exp_dir = self.outputs_dir / exp_id
        config_file = exp_dir / "config.yaml"
        
        if not config_file.exists():
            return None
            
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception as e:
            print(f"Error loading config for {exp_id}: {e}")
            return None

    def load_model_from_experiment(self, exp_id: str, model_name: str = "best_model.pt") -> Tuple[Optional[Any], Optional[H3Tokenizer]]:
        """Load model and tokenizer from an experiment directory."""
        cache_key = f"{exp_id}:{model_name}"
        
        if cache_key in self._model_cache:
            return self._model_cache[cache_key], self._tokenizer_cache.get(cache_key)
            
        # Load config
        config = self._load_experiment_config(exp_id)
        if config is None:
            return None, None
            
        # Build tokenizer
        tok_cfg = config.get("tokenizer", {})
        tokenizer = H3Tokenizer(
            resolution=int(tok_cfg.get("resolution", 10)),
            vocab_size=int(tok_cfg.get("vocab_size", 270))
        )
        
        # Build model
        model_cfg = config.get("model", {})
        model = build_model(model_cfg, vocab_size=tokenizer.get_vocab_size())
        
        # Load checkpoint
        exp_dir = self.outputs_dir / exp_id
        model_path = exp_dir / "models" / model_name
        
        if not model_path.exists():
            # Try other models
            model_files = list((exp_dir / "models").glob("*.pt"))
            if not model_files:
                return None, None
            model_path = model_files[0]
            
        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
            state_dict = checkpoint["model_state_dict"]
            for prefix in ("_orig_mod.",):
                if any(k.startswith(prefix) for k in state_dict):
                    state_dict = {k[len(prefix):]: v for k, v in state_dict.items()}
                    break
            model.load_state_dict(state_dict)
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            return None, None
            
        model.to(self.device)
        model.eval()
        
        # Cache
        self._model_cache[cache_key] = model
        self._tokenizer_cache[cache_key] = tokenizer
        
        # Manage cache size
        if len(self._model_cache) > self._max_cache_size:
            oldest_key = next(iter(self._model_cache))
            del self._model_cache[oldest_key]
            if oldest_key in self._tokenizer_cache:
                del self._tokenizer_cache[oldest_key]
                
        return model, tokenizer

    def predict(
        self,
        context_coords: List[List[float]],
        model,
        tokenizer,
        num_cells: int = 2,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        neighbor_radius: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Perform trajectory prediction from context coordinates."""
        # Encode context
        context_tokens = []
        context_h3_cells = []
        for lat, lon in context_coords:
            context_tokens.extend(tokenizer.encode_cell_tokens(float(lat), float(lon)))
            context_h3_cells.append(tokenizer.latlng_to_h3(float(lat), float(lon)))
            
        input_ids = torch.tensor([context_tokens], dtype=torch.long, device=self.device)
        
        # Generate
        with torch.no_grad():
            generated = constrained_generate(
                model=model,
                tokenizer=tokenizer,
                input_ids=input_ids,
                num_cells=num_cells,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                neighbor_radius=neighbor_radius
            )
            
        # Decode prediction
        pred_ids = generated[0, len(context_tokens):].cpu().tolist()
        pred_traj = tokenizer.decode_token_sequence(pred_ids)
        
        # Get H3 cells
        pred_h3_cells = []
        for start in range(0, len(pred_ids), tokenizer.cell_token_length):
            cell_ids = pred_ids[start:start + tokenizer.cell_token_length]
            if len(cell_ids) != tokenizer.cell_token_length:
                continue
            try:
                decoded = tokenizer.decode_cell_token_ids(cell_ids)
                pred_h3_cells.append(decoded.h3_cell)
            except Exception:
                pred_h3_cells.append("")
                
        return {
            "predicted_coords": [[float(lat), float(lon)] for lat, lon in pred_traj],
            "predicted_h3_cells": pred_h3_cells,
            "predicted_h3_boundaries": h3_cell_boundaries(pred_h3_cells),
            "predicted_path_h3_boundaries": h3_path_boundaries(context_h3_cells[-1:] + pred_h3_cells),
        }

    def _build_saved_experiment_dataset(
        self,
        exp_id: str,
        tokenizer: H3Tokenizer,
        config: Dict[str, Any],
        split_name: str,
    ) -> TrajectoryTokenDataset:
        exp_dir = self.outputs_dir / exp_id
        split_path = exp_dir / f"{split_name}_trajectories.json"
        if not split_path.exists():
            raise FileNotFoundError(f"{split_name}_trajectories.json not found for this experiment")

        trajectories = load_trajectory_json(str(split_path))
        dataset, _ = build_dataset_from_trajectories(
            trajectories,
            config.get("data", {}),
            tokenizer,
            split_name,
        )
        return dataset

    def predict_test_samples(
        self,
        exp_id: str,
        model_name: str = "best_model.pt",
        sample_count: int = 10,
        start_index: int = 0,
        num_cells: int = 2,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        neighbor_radius: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run fresh inference on a slice of the experiment test split."""
        config = self._load_experiment_config(exp_id)
        if config is None:
            raise FileNotFoundError("Experiment config not found")

        model, tokenizer = self.load_model_from_experiment(exp_id, model_name=model_name)
        if model is None or tokenizer is None:
            raise RuntimeError("Failed to load model")

        dataset = self._build_saved_experiment_dataset(exp_id, tokenizer, config, split_name="test")
        data_cfg = config.get("data", {})
        test_dataset = dataset
        total_test_samples = len(test_dataset)

        if total_test_samples == 0:
            raise ValueError("Test split is empty")

        start = min(max(int(start_index), 0), total_test_samples)
        count = max(int(sample_count), 1)
        end = min(start + count, total_test_samples)
        if start >= end:
            return {
                "total_test_samples": total_test_samples,
                "start_index": start,
                "sample_count": 0,
                "metrics": {"n_samples": 0},
                "samples": [],
            }

        subset = Subset(test_dataset, list(range(start, end)))
        loader = DataLoader(
            subset,
            batch_size=1,
            shuffle=False,
            collate_fn=collate_token_batch,
            num_workers=0,
        )
        gen_cfg = dict(config.get("generation", {}))
        gen_cfg.update(
            {
                "num_cells": int(num_cells),
                "temperature": float(temperature),
                "top_k": int(top_k),
                "top_p": float(top_p),
                "neighbor_radius": neighbor_radius,
            }
        )

        metrics, samples = run_inference(
            model=model,
            tokenizer=tokenizer,
            test_loader=loader,
            gen_cfg=gen_cfg,
            device=self.device,
            context_length=int(data_cfg["context_length"]),
            num_samples=len(subset),
        )

        for offset, sample in enumerate(samples):
            sample["sample_id"] = start + offset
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

        return {
            "total_test_samples": total_test_samples,
            "start_index": start,
            "sample_count": len(samples),
            "metrics": metrics,
            "samples": samples,
        }
