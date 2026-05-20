"""
Training metrics printer — 在终端中展示结构化的训练进度和指标。

替代简单的 print() 分散在各处的做法，提供统一的、格式化的输出。
"""

from __future__ import annotations

import os
import time
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional, Any


@dataclass
class StepMetrics:
    """单步训练指标"""
    step: int
    loss: float
    learning_rate: float
    grad_norm: float
    tokens_per_second: float
    timestamp: str = ""


@dataclass
class ValidationMetrics:
    """验证集指标"""
    step: int
    loss: float
    perplexity: float
    timestamp: str = ""


class Printer:
    """
    训练日志输出器。

    职责：
    - 在终端中输出格式化的进度条和指标表格（不依赖 matplotlib）
    - 将指标序列化为 JSON 文件，供后续可视化
    - 同时写入文本日志文件
    """

    def __init__(
        self,
        log_dir: str,
        experiment_name: str = "",
        log_steps: int = 10,
        total_steps: int = 0,
        silent: bool = True,
    ):
        self.log_dir = log_dir
        self.log_steps = log_steps
        self.total_steps = total_steps
        self.silent = silent
        self.experiment_name = experiment_name or datetime.now().strftime("%Y%m%d_%H%M%S")

        os.makedirs(log_dir, exist_ok=True)

        self.step_metrics: List[StepMetrics] = []
        self.val_metrics: List[ValidationMetrics] = []

        self.log_file = os.path.join(log_dir, f"training_{self.experiment_name}.log")
        self.metrics_file = os.path.join(log_dir, f"metrics_{self.experiment_name}.json")

        # 初始化日志文件
        with open(self.log_file, "w", encoding="utf-8") as f:
            f.write(f"MixTRAJ Training Log — {self.experiment_name}\n")
            f.write(f"Started: {datetime.now().isoformat()}\n")
            f.write("=" * 80 + "\n")

    def log_step(self, metrics: StepMetrics) -> None:
        """记录并打印单步指标"""
        self.step_metrics.append(metrics)

        if metrics.step % self.log_steps == 0 or metrics.step == 1 or metrics.step == self.total_steps:
            self._print_step(metrics)

    def log_validation(self, metrics: ValidationMetrics) -> None:
        """记录验证结果"""
        self.val_metrics.append(metrics)
        self._print_validation(metrics)

    def log_config(self, cfg: Dict[str, Any]) -> None:
        """记录配置信息"""
        self._write_line("=" * 80)
        self._write_line("CONFIG:")
        flat = self._flatten_dict(cfg)
        for key in sorted(flat):
            self._write_line(f"  {key}: {flat[key]}")
        self._write_line("=" * 80)

    def finish(self, final_metrics: Optional[Dict[str, Any]] = None) -> None:
        """训练完成，打印总结并保存"""
        duration = self._elapsed_since_start()
        self._print_summary(duration)

        # 保存所有指标到 JSON
        data = {
            "experiment_name": self.experiment_name,
            "total_steps": self.total_steps,
            "duration_seconds": duration,
            "training_steps": [asdict(m) for m in self.step_metrics],
            "validation": [asdict(v) for v in self.val_metrics],
        }
        if final_metrics:
            data["final_metrics"] = final_metrics

        with open(self.metrics_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        self._write_line(f"\nMetrics saved to: {self.metrics_file}")
        self._write_line(f"Log saved to: {self.log_file}")

    # ---- internal helpers ----

    def _start_time(self) -> float:
        if not hasattr(self, "_t0"):
            self._t0 = time.time()
        return self._t0

    def _elapsed_since_start(self) -> float:
        return time.time() - self._start_time()

    def _write_line(self, line: str) -> None:
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _echo(self, line: str) -> None:
        if not self.silent:
            print(line)

    def _print_step(self, m: StepMetrics) -> None:
        progress = ""
        if self.total_steps > 0:
            pct = m.step / self.total_steps * 100
            bar_len = 20
            filled = int(bar_len * m.step / self.total_steps)
            bar = "#" * filled + "-" * (bar_len - filled)
            progress = f" [{bar}] {pct:5.1f}%"

        line = (
            f"Step {m.step:>6d}/{self.total_steps}{progress} | "
            f"Loss: {m.loss:.4f} | "
            f"LR: {m.learning_rate:.2e} | "
            f"Grad: {m.grad_norm:.4f} | "
            f"tok/s: {m.tokens_per_second:.0f}"
        )
        self._echo(f"    {line}")
        self._write_line(line)

    def _print_validation(self, m: ValidationMetrics) -> None:
        line = (
            f"Validation @ Step {m.step:>6d} | "
            f"Loss: {m.loss:.4f} | "
            f"PPL: {m.perplexity:.2f}"
        )
        self._echo(f"    {line}")
        self._write_line(f"[VAL] {line}")

    def _print_summary(self, duration: float) -> None:
        if not self.step_metrics:
            return
        best = min(self.step_metrics, key=lambda m: m.loss)
        last = self.step_metrics[-1]
        lines = [
            "",
            "=" * 60,
            "  Training Summary",
            "=" * 60,
            f"  Total steps:   {last.step}",
            f"  Duration:      {duration:.1f}s ({duration/60:.1f}m)",
            f"  Best loss:     {best.loss:.4f} @ step {best.step}",
            f"  Final loss:    {last.loss:.4f}",
        ]
        if self.val_metrics:
            best_val = min(self.val_metrics, key=lambda m: m.loss)
            lines.append(f"  Best val loss: {best_val.loss:.4f} (PPL: {best_val.perplexity:.2f}) @ step {best_val.step}")
        lines.append("=" * 60)

        for line in lines:
            self._echo(line)
            self._write_line(line)

    @staticmethod
    def _flatten_dict(d: Any, prefix: str = "") -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        if isinstance(d, dict):
            for k, v in d.items():
                result.update(Printer._flatten_dict(v, f"{prefix}.{k}" if prefix else k))
        else:
            result[prefix] = d
        return result