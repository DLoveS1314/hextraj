"""Training loop utilities for MixTRAJ-style language models."""

from __future__ import annotations

import math
import os
import re
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mixtraj.printer import Printer, StepMetrics, ValidationMetrics


class TrainingRunner:
    """Generic trainer for autoregressive trajectory token models."""

    def __init__(
        self,
        model: nn.Module,
        train_cfg: Dict,
        output_dir: str,
        printer: Printer,
        device: torch.device,
    ) -> None:
        self.model = model
        self.cfg = train_cfg
        self.output_dir = output_dir
        self.printer = printer
        self.device = device
        self.model.to(device)

        lr = float(train_cfg.get("learning_rate", 0.0005))
        wd = float(train_cfg.get("weight_decay", 0.01))
        optim_name = str(train_cfg.get("optimizer", "adamw")).lower()
        if optim_name == "adamw":
            self.optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=lr,
                weight_decay=wd,
                betas=(float(train_cfg.get("beta1", 0.9)), float(train_cfg.get("beta2", 0.95))),
                eps=float(train_cfg.get("epsilon", 1e-8)),
            )
        elif optim_name == "adam":
            self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        elif optim_name == "sgd":
            self.optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
        else:
            raise ValueError(f"Unknown optimizer: {optim_name}")

        self.num_steps = int(train_cfg.get("num_steps", 1000))
        self.warmup_steps = int(train_cfg.get("warmup_steps", 0))
        self.grad_accum = int(train_cfg.get("gradient_accumulation_steps", 1))
        self.max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
        self.global_step = 0
        self.best_val_loss = float("inf")

        sched_name = str(train_cfg.get("scheduler", "cosine")).lower()
        scheduler_steps = max(1, self.num_steps - self.warmup_steps)
        if sched_name == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=scheduler_steps,
                eta_min=lr * float(train_cfg.get("min_lr_ratio", 0.1)),
            )
        elif sched_name == "linear":
            self.scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=float(train_cfg.get("min_lr_ratio", 0.1)),
                total_iters=scheduler_steps,
            )
        else:
            self.scheduler = None

    def train(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> nn.Module:
        if len(train_loader) == 0:
            raise ValueError("train_loader is empty")

        print(f"\n[5] 开始训练 ({self.num_steps} optimizer steps)...")
        print(f"    设备: {self.device}")
        print(f"    优化器: {self.cfg.get('optimizer', 'adamw')}, LR={self.cfg.get('learning_rate', '?')}")
        print(f"    梯度累积: {self.grad_accum} steps")
        print(f"    参数量: {self._count_parameters():,}")

        log_steps = int(self.cfg.get("log_steps", 10))
        eval_steps = int(self.cfg.get("eval_steps", 50))
        save_steps = int(self.cfg.get("save_steps", 10))
        keep_last_checkpoints = int(self.cfg.get("keep_last_checkpoints", 3))

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        data_iter = iter(train_loader)

        while self.global_step < self.num_steps:
            step_loss = 0.0
            tokens_this_step = 0
            step_start = time.time()

            for _ in range(self.grad_accum):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    batch = next(data_iter)

                input_ids = batch["input_ids"].to(self.device)
                outputs = self.model(input_ids)
                loss = outputs["loss"]
                if loss is None:
                    raise RuntimeError("model did not return a training loss")
                (loss / self.grad_accum).backward()
                step_loss += float(loss.item())
                tokens_this_step += int(input_ids.numel())

            grad_norm = 0.0
            if self.max_grad_norm > 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm).item())

            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.global_step += 1
            self._step_scheduler()

            if self.global_step % log_steps == 0 or self.global_step == 1 or self.global_step == self.num_steps:
                elapsed = time.time() - step_start
                self.printer.log_step(
                    StepMetrics(
                        step=self.global_step,
                        loss=step_loss / max(1, self.grad_accum),
                        learning_rate=float(self.optimizer.param_groups[0]["lr"]),
                        grad_norm=grad_norm,
                        tokens_per_second=tokens_this_step / max(elapsed, 1e-8),
                    )
                )

            if val_loader is not None and len(val_loader) > 0 and self.global_step % eval_steps == 0:
                val_loss, val_ppl = self._validate(val_loader)
                self.printer.log_validation(ValidationMetrics(step=self.global_step, loss=val_loss, perplexity=val_ppl))
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self._save_checkpoint("best_model", self.global_step, val_loss, val_ppl)

            if save_steps > 0 and self.global_step % save_steps == 0:
                self._save_checkpoint(f"{self.global_step}_checkpoint", self.global_step)
                self._cleanup_step_checkpoints(keep_last_checkpoints)

        self._save_checkpoint("final_model", self.global_step)
        return self.model

    def load_checkpoint(self, checkpoint_path: str) -> int:
        """Restore model and optimizer state from a checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.global_step = int(checkpoint.get("global_step", 0))
        self.best_val_loss = float(checkpoint.get("val_loss", self.best_val_loss))
        print(f"    [RESUME] Loaded checkpoint: {checkpoint_path}")
        print(f"    [RESUME] Continue from step: {self.global_step}")
        return self.global_step

    def _step_scheduler(self) -> None:
        base_lr = float(self.cfg.get("learning_rate", 0.0005))
        if self.warmup_steps > 0 and self.global_step <= self.warmup_steps:
            factor = self.global_step / max(1, self.warmup_steps)
            for group in self.optimizer.param_groups:
                group["lr"] = base_lr * factor
        elif self.scheduler is not None:
            self.scheduler.step()

    @torch.no_grad()
    def _validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        for batch in val_loader:
            input_ids = batch["input_ids"].to(self.device)
            outputs = self.model(input_ids)
            loss = outputs["loss"]
            if loss is not None:
                total_loss += float(loss.item())
                num_batches += 1
        self.model.train()
        avg_loss = total_loss / max(1, num_batches)
        perplexity = math.exp(avg_loss) if avg_loss < 100 else float("inf")
        return avg_loss, perplexity

    def _save_checkpoint(
        self,
        name: str,
        step: int,
        val_loss: Optional[float] = None,
        val_ppl: Optional[float] = None,
    ) -> str:
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, f"{name}.pt")
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "global_step": step,
            "config": self.cfg,
        }
        if val_loss is not None:
            checkpoint["val_loss"] = val_loss
            checkpoint["val_perplexity"] = val_ppl
        torch.save(checkpoint, path)
        print(f"    [CHECKPOINT] Saved: {path}")
        return path

    def _cleanup_step_checkpoints(self, keep_last: int) -> None:
        if keep_last <= 0:
            return
        if not os.path.isdir(self.output_dir):
            return

        step_checkpoints = []
        for filename in os.listdir(self.output_dir):
            match = re.match(r"^(\d+)_checkpoint\.pt$", filename) or re.match(r"^checkpoint_step_(\d+)\.pt$", filename)
            if match:
                step_checkpoints.append((int(match.group(1)), os.path.join(self.output_dir, filename)))

        step_checkpoints.sort(key=lambda item: item[0], reverse=True)
        for _, path in step_checkpoints[keep_last:]:
            try:
                os.remove(path)
                print(f"    [CHECKPOINT] Removed old checkpoint: {path}")
            except OSError:
                pass

    def _count_parameters(self) -> int:
        if hasattr(self.model, "count_parameters"):
            return int(self.model.count_parameters())
        return sum(param.numel() for param in self.model.parameters())
