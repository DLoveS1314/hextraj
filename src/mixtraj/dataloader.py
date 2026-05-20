"""Dataloader construction for MixTRAJ experiments."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


def collate_token_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Stack fixed-length token samples into a mini-batch."""
    return {
        "input_ids": torch.stack([item["input_ids"] for item in batch]),
        "source_trajectory_idx": torch.stack([item["source_trajectory_idx"] for item in batch]),
        "start_token_idx": torch.stack([item["start_token_idx"] for item in batch]),
    }


def build_dataloaders_from_splits(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    train_cfg: Dict,
) -> Tuple[DataLoader, DataLoader, DataLoader, Tuple[int, int, int]]:
    """Create dataloaders from already split datasets."""
    batch_size = int(train_cfg.get("batch_size", 1))
    val_batch_size = int(train_cfg.get("val_batch_size", batch_size))
    num_workers = int(train_cfg.get("num_workers", 0))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_token_batch,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        collate_fn=collate_token_batch,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_token_batch,
        num_workers=0,
    )
    sizes = (len(train_dataset), len(val_dataset), len(test_dataset))
    return train_loader, val_loader, test_loader, sizes
