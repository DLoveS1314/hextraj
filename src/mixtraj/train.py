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
from tqdm import tqdm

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
        self.use_amp = bool(train_cfg.get("use_amp", False)) and device.type == "cuda"
        amp_dtype_str = str(train_cfg.get("amp_dtype", "float16")).lower()
        if amp_dtype_str == "bfloat16":
            self.amp_dtype = torch.bfloat16
        elif amp_dtype_str == "float16":
            self.amp_dtype = torch.float16
        else:
            raise ValueError(f"Unknown amp_dtype: {amp_dtype_str}. Use 'float16' or 'bfloat16'.")
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp and self.amp_dtype == torch.float16)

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
        eval_steps = int(self.cfg.get("eval_steps") or self.cfg.get("val_steps", 50))
        save_steps = int(self.cfg.get("save_steps", 10))
        keep_last_checkpoints = int(self.cfg.get("keep_last_checkpoints", 3))

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        data_iter = iter(train_loader)

        # tqdm 进度条：实时显示 step、loss、lr、grad_norm、val_loss
        pbar = tqdm(
            total=self.num_steps,
            initial=self.global_step,
            desc="Training",
            unit="step",
            dynamic_ncols=True,
        )

        # 训练主循环：每个迭代执行一次 optimizer step（一次权重更新）
        while self.global_step < self.num_steps:
            # GPU 上累计本 step 内所有 micro-batch 的 loss，最后 .item() 一次避免多次 GPU→CPU 同步
            step_loss = torch.tensor(0.0, device=self.device)
            # 本 step 处理的 token 总数，用于计算吞吐量
            tokens_this_step = 0
            # 记录 step 起始时间，用于计算 tokens/sec
            step_start = time.time()

            # 梯度累积循环：grad_accum 个 micro-batch 共享一次 optimizer.step()
            for _ in range(self.grad_accum):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    # 数据耗尽时重置迭代器，实现 epoch 内循环复用
                    data_iter = iter(train_loader)
                    batch = next(data_iter)

                # 将 input_ids 从 CPU 传输到 GPU
                input_ids = batch["input_ids"].to(self.device)
                # AMP 自动混合精度上下文：前向用 fp16/bf16 降低显存，反向自动处理精度
                with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                    # 模型前向传播，计算 CLM cross-entropy loss
                    outputs = self.model(input_ids)
                    loss = outputs["loss"]
                if loss is None:
                    raise RuntimeError("model did not return a training loss")
                # 反向传播：GradScaler 将 loss 缩放后反向，防止 fp16 梯度下溢
                # 除以 grad_accum 使多次 micro-batch 的梯度平均等效于大 batch
                self.scaler.scale(loss / self.grad_accum).backward()
                # detach() 切断计算图，只保留标量值用于累计（GPU tensor，不同步 CPU）
                step_loss += loss.detach()
                tokens_this_step += int(input_ids.numel())

            # 梯度范数初始化为 0（若未启用 clip）
            grad_norm = 0.0
            if self.max_grad_norm > 0:
                # 梯度裁剪前先 unscale：将 scaler 缩放的梯度恢复原始值
                self.scaler.unscale_(self.optimizer)
                # 对全体参数梯度做 L2 范数裁剪，防止梯度爆炸
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm).item())

            # scaler.step()：若启用 fp16 scaler，则 scale 后再 step；若 bf16 / 禁用，退化为普通 optimizer.step()
            self.scaler.step(self.optimizer)
            # scaler.update()：动态调整缩放因子（fp16 时根据溢出情况自动增大/缩小 scale）
            self.scaler.update()
            # 清空梯度（set_to_none=True 用 None 取代全零张量，更省显存）
            self.optimizer.zero_grad(set_to_none=True)
            # optimizer step 计数 +1
            self.global_step += 1
            # 更新学习率调度器（warmup → cosine/linear decay）
            self._step_scheduler()

            # 每步都计算 avg_loss 用于 tqdm postfix 实时显示
            avg_loss = float((step_loss / max(1, self.grad_accum)).item())
            current_lr = float(self.optimizer.param_groups[0]["lr"])

            # tqdm 进度条更新
            pbar.update(1)
            postfix = {"loss": f"{avg_loss:.4f}", "lr": f"{current_lr:.2e}"}
            if grad_norm > 0:
                postfix["grad"] = f"{grad_norm:.2f}"

            # 日志记录：首步 / 末步 / 每 log_steps 步输出一次训练指标（写入文件日志）
            if self.global_step % log_steps == 0 or self.global_step == 1 or self.global_step == self.num_steps:
                elapsed = time.time() - step_start
                self.printer.log_step(
                    StepMetrics(
                        step=self.global_step,
                        loss=avg_loss,
                        learning_rate=current_lr,
                        grad_norm=grad_norm,
                        tokens_per_second=tokens_this_step / max(elapsed, 1e-8),
                    )
                )

            # 验证：每 eval_steps 步在验证集上计算 loss 和困惑度
            if val_loader is not None and len(val_loader) > 0 and self.global_step % eval_steps == 0:
                val_loss, val_ppl = self._validate(val_loader)
                self.printer.log_validation(ValidationMetrics(step=self.global_step, loss=val_loss, perplexity=val_ppl))
                postfix["val"] = f"{val_loss:.4f}"
                # 若当前验证 loss 优于历史最优，保存 best_model checkpoint
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self._save_checkpoint("best_model", self.global_step, val_loss, val_ppl)

            pbar.set_postfix(postfix)

            # 定期保存中间 checkpoint（支持断点续训）
            if save_steps > 0 and self.global_step % save_steps == 0:
                self._save_checkpoint(f"{self.global_step}_checkpoint", self.global_step)
                # 删除旧 checkpoint，只保留最近 N 个
                self._cleanup_step_checkpoints(keep_last_checkpoints)

        pbar.close()
        # 训练结束，保存最终模型
        self._save_checkpoint("final_model", self.global_step)
        return self.model

    def _get_raw_model(self) -> nn.Module:
        if hasattr(self.model, "_orig_mod"):
            return self.model._orig_mod
        return self.model

    def load_checkpoint(self, checkpoint_path: str) -> int:
        """Restore model and optimizer state from a checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        state_dict = checkpoint["model_state_dict"]
        if hasattr(self.model, "_orig_mod"):
            state_dict = {
                k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v
                for k, v in state_dict.items()
            }
        self.model.load_state_dict(state_dict)
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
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
        max_batches = int(self.cfg.get("max_val_batches", 0))

        val_iter = tqdm(
            val_loader,
            desc="Validate",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
            total=max_batches if max_batches else None,
        )
        for batch in val_iter:
            input_ids = batch["input_ids"].to(self.device)
            with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                outputs = self.model(input_ids)
                loss = outputs["loss"]
            if loss is not None:
                total_loss += float(loss.item()) * input_ids.shape[0]
                num_batches += input_ids.shape[0]
            if max_batches and num_batches >= max_batches:
                break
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
            "model_state_dict": self._get_raw_model().state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler_state_dict": self.scaler.state_dict(),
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
