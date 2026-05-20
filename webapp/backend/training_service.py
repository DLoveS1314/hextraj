"""Background training and data generation task management for the MixTRAJ web app."""

from __future__ import annotations

import json
import re
import os
import subprocess
import sys
import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import yaml


STEP_RE = re.compile(
    r"Step\s+(?P<step>\d+)\s*/\s*(?P<total>\d+).*?"
    r"Loss:\s*(?P<loss>[0-9.eE+-]+).*?"
    r"LR:\s*(?P<lr>[0-9.eE+-]+).*?"
    r"tok/s:\s*(?P<tokens>[0-9.eE+-]+)"
)
VAL_RE = re.compile(
    r"Validation\s+@\s+Step\s+(?P<step>\d+).*?"
    r"Loss:\s*(?P<loss>[0-9.eE+-]+).*?"
    r"PPL:\s*(?P<ppl>[0-9.eE+-]+)"
)


@dataclass
class TrainingRun:
    """Mutable state for one launched training process."""

    id: str
    command: List[str]
    experiment_name: str
    config_path: str
    status: str = "queued"
    pid: Optional[int] = None
    returncode: Optional[int] = None
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    ended_at: Optional[str] = None
    output_dir: Optional[str] = None
    log_lines: Deque[str] = field(default_factory=lambda: deque(maxlen=300))
    metric_history: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=1000))
    progress: Dict[str, Any] = field(default_factory=dict)
    process: Optional[subprocess.Popen] = field(default=None, repr=False)


class TrainingService:
    """Launches training scripts and keeps a small in-memory task registry."""

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self.project_root = (project_root or Path(__file__).resolve().parents[2]).resolve()
        self.configs_dir = self.project_root / "configs"
        self.outputs_dir = self.project_root / "outputs"
        self.script_path = self.project_root / "scripts" / "run_training.py"
        self._runs: Dict[str, TrainingRun] = {}
        self._lock = threading.Lock()

    def list_configs(self) -> List[Dict[str, str]]:
        """Return YAML/JSON config files available for training."""
        if not self.configs_dir.exists():
            return []
        configs = []
        for path in sorted(self.configs_dir.iterdir()):
            if path.suffix.lower() in {".yaml", ".yml", ".json"} and path.is_file():
                configs.append({"name": path.name, "path": str(path.relative_to(self.project_root))})
        return configs

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """Return checkpoints under outputs/*/models."""
        checkpoints: List[Dict[str, Any]] = []
        if not self.outputs_dir.exists():
            return checkpoints

        for model_path in sorted(self.outputs_dir.glob("*/models/*.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
            exp_dir = model_path.parent.parent
            step = None
            match = re.match(r"(\d+)_checkpoint$", model_path.stem) or re.search(r"step_(\d+)", model_path.stem)
            if match:
                step = int(match.group(1))
            elif model_path.stem == "final_model":
                step = self._read_checkpoint_step(model_path)
            checkpoints.append(
                {
                    "experiment_id": exp_dir.name,
                    "name": model_path.name,
                    "path": str(model_path.relative_to(self.project_root)),
                    "step": step,
                    "modified_at": datetime.fromtimestamp(model_path.stat().st_mtime).isoformat(timespec="seconds"),
                }
            )
        return checkpoints

    def load_config_file(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load a YAML/JSON config file from the project."""
        resolved_config = self._resolve_config_path(config_path)
        with open(resolved_config, "r", encoding="utf-8") as file:
            if resolved_config.suffix.lower() in {".yaml", ".yml"}:
                config = yaml.safe_load(file) or {}
            else:
                config = json.load(file)
        return self._with_training_defaults(config)

    def save_config_variant(self, base_config_path: str, values: Dict[str, Any]) -> Dict[str, Any]:
        """Merge edited hyperparameters into a new config file under configs/."""
        resolved_config = self._resolve_config_path(base_config_path)
        base_config = self.load_config_file(str(resolved_config.relative_to(self.project_root)))
        clean_values = self._strip_empty_values(values or {})
        if not clean_values:
            raise ValueError("No hyperparameter changes were provided")

        changed_keys = self._changed_keys(base_config, clean_values)
        if not changed_keys:
            raise ValueError("No effective hyperparameter changes were provided")

        merged = self._deep_merge_dict(dict(base_config), clean_values)
        filename = self._build_config_filename(resolved_config.stem, changed_keys, clean_values)
        target = self.configs_dir / filename
        suffix = 2
        while target.exists():
            target = self.configs_dir / f"{Path(filename).stem}_{suffix}.yaml"
            suffix += 1

        with open(target, "w", encoding="utf-8") as file:
            yaml.safe_dump(merged, file, default_flow_style=False, allow_unicode=True, sort_keys=False)

        return {
            "name": target.name,
            "path": str(target.relative_to(self.project_root)),
            "changed_keys": changed_keys,
        }

    def start_run(
        self,
        config_path: Optional[str] = None,
        experiment_name: Optional[str] = None,
        seed: Optional[int] = None,
        num_steps: Optional[int] = None,
        dataset_dir: Optional[str] = None,
        resume_checkpoint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Start a training process and return its initial status."""
        resolved_config = self._resolve_config_path(config_path)
        run_id = uuid.uuid4().hex[:12]
        resume_path = self._resolve_checkpoint_path(resume_checkpoint) if resume_checkpoint else None
        default_prefix = "resume" if resume_path else "web"
        exp_name = self._normalize_experiment_name(experiment_name) or f"{default_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        output_dir = self.outputs_dir / exp_name

        command = [
            sys.executable,
            str(self.script_path),
            "--config",
            str(resolved_config),
            "--output.experiment_name",
            exp_name,
        ]
        if seed is not None:
            command.extend(["--seed", str(seed)])
        if num_steps is not None:
            command.extend(["--training.num_steps", str(num_steps)])
        if dataset_dir:
            normalized_dataset = dataset_dir.replace("\\", "/").rstrip("/")
            command.extend(
                [
                    "--data.train_path",
                    f"{normalized_dataset}/train.json",
                    "--data.val_path",
                    f"{normalized_dataset}/val.json",
                    "--data.test_path",
                    f"{normalized_dataset}/test.json",
                ]
            )
        if resume_path:
            command.extend(["--resume_checkpoint", str(resume_path)])

        run = TrainingRun(
            id=run_id,
            command=command,
            experiment_name=exp_name,
            config_path=str(resolved_config.relative_to(self.project_root)),
            output_dir=str(output_dir),
        )

        with self._lock:
            self._runs[run_id] = run

        thread = threading.Thread(target=self._launch_and_watch, args=(run,), daemon=True)
        thread.start()
        return self._serialize(run)

    def _read_checkpoint_step(self, checkpoint_path: Path) -> Optional[int]:
        try:
            import torch

            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            return int(checkpoint.get("global_step")) if checkpoint.get("global_step") is not None else None
        except Exception:
            return None

    def list_runs(self) -> List[Dict[str, Any]]:
        with self._lock:
            runs = list(self._runs.values())
        return [self._serialize(run, include_log=False) for run in sorted(runs, key=lambda r: r.started_at, reverse=True)]

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            run = self._runs.get(run_id)
        if run is None:
            return None
        return self._serialize(run)

    def stop_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            run = self._runs.get(run_id)
            process = run.process if run else None
        if run is None:
            return None
        if process is not None and process.poll() is None:
            run.status = "stopping"
            process.terminate()
        return self._serialize(run)

    def _launch_and_watch(self, run: TrainingRun) -> None:
        try:
            run.status = "running"
            env = os.environ.copy()
            if os.name == "nt":
                env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

            process = subprocess.Popen(
                run.command,
                cwd=str(self.project_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            run.process = process
            run.pid = process.pid

            assert process.stdout is not None
            for line in process.stdout:
                self._append_line(run, line.rstrip())

            run.returncode = process.wait()
            if run.status == "stopping":
                run.status = "stopped"
            else:
                run.status = "completed" if run.returncode == 0 else "failed"
        except Exception as exc:
            run.status = "failed"
            self._append_line(run, f"[webapp] failed to launch training: {exc}")
        finally:
            run.ended_at = datetime.now().isoformat(timespec="seconds")

    def _append_line(self, run: TrainingRun, line: str) -> None:
        if not line:
            return
        run.log_lines.append(line)
        step_match = STEP_RE.search(line)
        if step_match:
            step = int(step_match.group("step"))
            total = int(step_match.group("total"))
            run.progress.update(
                {
                    "step": step,
                    "total_steps": total,
                    "percent": round(step / max(total, 1) * 100, 2),
                    "loss": float(step_match.group("loss")),
                    "learning_rate": float(step_match.group("lr")),
                    "tokens_per_second": float(step_match.group("tokens")),
                }
            )
            run.metric_history.append(
                {
                    "type": "train",
                    "step": step,
                    "loss": float(step_match.group("loss")),
                    "learning_rate": float(step_match.group("lr")),
                    "tokens_per_second": float(step_match.group("tokens")),
                }
            )
            return

        val_match = VAL_RE.search(line)
        if val_match:
            val_step = int(val_match.group("step"))
            val_loss = float(val_match.group("loss"))
            val_ppl = float(val_match.group("ppl"))
            run.progress.update(
                {
                    "validation_step": val_step,
                    "validation_loss": val_loss,
                    "perplexity": val_ppl,
                }
            )
            run.metric_history.append(
                {
                    "type": "validation",
                    "step": val_step,
                    "loss": val_loss,
                    "perplexity": val_ppl,
                }
            )

    def generate_splits(
        self,
        config_path: Optional[str] = None,
        n_trajectories: Optional[int] = None,
        points_per_trajectory: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run generate_synthetic_splits.py synchronously and return split stats."""
        resolved_config = self._resolve_config_path(config_path)
        gen_script = self.project_root / "scripts" / "generate_synthetic_splits.py"

        command = [
            sys.executable,
            str(gen_script),
            "--config",
            str(resolved_config),
        ]
        if seed is not None:
            command.extend(["--seed", str(seed)])
        if n_trajectories is not None:
            command.extend(["--data.n_trajectories", str(n_trajectories)])
        if points_per_trajectory is not None:
            command.extend(["--data.points_per_trajectory", str(points_per_trajectory)])

        env = os.environ.copy()
        if os.name == "nt":
            env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        env.setdefault("PYTHONPATH", str(self.project_root / "src"))

        try:
            result = subprocess.run(
                command,
                cwd=str(self.project_root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "failed",
                "output_dir": "",
                "train_count": 0,
                "val_count": 0,
                "test_count": 0,
                "message": "数据生成超时（300秒）",
            }

        if result.returncode != 0:
            error_msg = result.stderr.strip() or result.stdout.strip() or "未知错误"
            return {
                "status": "failed",
                "output_dir": "",
                "train_count": 0,
                "val_count": 0,
                "test_count": 0,
                "message": f"生成失败: {error_msg[:500]}",
            }

        cfg = self.load_config_file(str(resolved_config.relative_to(self.project_root)))
        dataset_dir = str(cfg.get("data", {}).get("dataset_dir", "data/synthetic"))
        out_dir = str(self.project_root / dataset_dir)

        # 优先从 latest_run.txt 获取实际输出子目录
        latest_run_file = self.project_root / dataset_dir / "latest_run.txt"
        if latest_run_file.exists():
            with open(latest_run_file, "r") as f:
                actual_out = f.read().strip()
            if os.path.isdir(actual_out):
                out_dir = actual_out

        # Try to count split files as a sanity check
        train_count = val_count = test_count = 0
        current_out = Path(out_dir)
        for name in ("train", "val", "test"):
            path = current_out / f"{name}.json"
            if path.exists():
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        records = json.load(f)
                    if isinstance(records, dict) and isinstance(records.get("trajectories"), list):
                        count = len(records["trajectories"])
                    else:
                        count = len(records) if isinstance(records, list) else 0
                    if name == "train":
                        train_count = count
                    elif name == "val":
                        val_count = count
                    else:
                        test_count = count
                except Exception:
                    pass

        return {
            "status": "completed",
            "output_dir": out_dir,
            "train_count": train_count,
            "val_count": val_count,
            "test_count": test_count,
            "message": (
                f"数据生成完成: train={train_count}, val={val_count}, test={test_count} 条轨迹"
            ),
        }

    def _resolve_config_path(self, config_path: Optional[str]) -> Path:
        if not config_path:
            config_path = "configs/demo_config.yaml"
        candidate = (self.project_root / config_path).resolve()
        if not candidate.exists() or not candidate.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        if self.project_root not in candidate.parents:
            raise ValueError("Config file must live inside the project")
        return candidate

    def _resolve_checkpoint_path(self, checkpoint_path: Optional[str]) -> Path:
        if not checkpoint_path:
            raise FileNotFoundError("Checkpoint path is required")
        candidate = (self.project_root / checkpoint_path).resolve()
        if not candidate.exists() or not candidate.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        if self.project_root not in candidate.parents:
            raise ValueError("Checkpoint must live inside the project")
        if candidate.suffix.lower() != ".pt":
            raise ValueError("Checkpoint must be a .pt file")
        return candidate

    @staticmethod
    def _normalize_experiment_name(name: Optional[str]) -> Optional[str]:
        if not name:
            return None
        normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
        return normalized.strip("._-") or None

    @classmethod
    def _strip_empty_values(cls, value: Any) -> Any:
        if isinstance(value, dict):
            cleaned = {}
            for key, item in value.items():
                stripped = cls._strip_empty_values(item)
                if stripped is not None:
                    cleaned[key] = stripped
            return cleaned or None
        if value == "":
            return None
        return value

    @classmethod
    def _deep_merge_dict(cls, base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
        merged = dict(base)
        for key, value in overlay.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = cls._deep_merge_dict(merged[key], value)
            else:
                merged[key] = value
        return merged

    @classmethod
    def _changed_keys(cls, base: Dict[str, Any], overlay: Dict[str, Any], prefix: str = "") -> List[str]:
        keys: List[str] = []
        for key, value in overlay.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                base_child = base.get(key, {}) if isinstance(base.get(key), dict) else {}
                keys.extend(cls._changed_keys(base_child, value, path))
            elif base.get(key) != value:
                keys.append(path)
        return keys

    @classmethod
    def _flatten_values(cls, values: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
        flat: Dict[str, Any] = {}
        for key, value in values.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                flat.update(cls._flatten_values(value, path))
            else:
                flat[path] = value
        return flat

    @classmethod
    def _build_config_filename(cls, base_stem: str, changed_keys: List[str], values: Dict[str, Any]) -> str:
        parts = []
        if "data.dataset_dir" in changed_keys:
            parts.append("dataset_dirchange")
        if any(key in changed_keys for key in ("data.train_path", "data.val_path", "data.test_path")):
            parts.append("splitchange")
        specific_data_keys = {"data.dataset_dir", "data.train_path", "data.val_path", "data.test_path"}
        if any(key.startswith("data.") and key not in specific_data_keys for key in changed_keys):
            parts.append("datachange")

        summary_rules = [
            ("tokenizer.", "tokenizerchange"),
            ("model.", "modelchange"),
            ("training.", "trainingchange"),
            ("generation.", "generationchange"),
            ("output.", "outputchange"),
        ]
        for prefix, label in summary_rules:
            if any(key.startswith(prefix) for key in changed_keys):
                parts.append(label)

        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", base_stem).strip("_") or "config"
        suffix = "_".join(parts[:4]) or "change"
        return f"{stem}_{suffix}.yaml"

    @staticmethod
    def _with_training_defaults(config: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(config, dict):
            return {}
        training = config.setdefault("training", {})
        if isinstance(training, dict):
            training.setdefault("save_steps", 10)
            training.setdefault("keep_last_checkpoints", 3)
        return config

    def _serialize(self, run: TrainingRun, include_log: bool = True) -> Dict[str, Any]:
        data = {
            "id": run.id,
            "status": run.status,
            "pid": run.pid,
            "returncode": run.returncode,
            "experiment_name": run.experiment_name,
            "config_path": run.config_path,
            "output_dir": run.output_dir,
            "started_at": run.started_at,
            "ended_at": run.ended_at,
            "progress": dict(run.progress),
            "command": " ".join(run.command),
        }
        data["progress"]["history"] = list(run.metric_history)
        if include_log:
            data["log"] = list(run.log_lines)
        return data
