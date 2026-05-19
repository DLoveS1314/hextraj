"""Dataset utilities for MixTRAJ training pipelines."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import Dataset


class TrajectoryTokenDataset(Dataset):
    """CLM dataset built from tokenized trajectories.

    Each sample is a fixed-length token sequence containing context and target
    tokens. The language-model loss is computed by shifting the sequence by one
    token inside the model.
    """

    def __init__(
        self,
        token_ids_list: Sequence[Sequence[int]],
        context_length: int,
        prediction_length: int,
        cell_token_length: int = 16,
        name: str = "dataset",
    ) -> None:
        self.name = name
        self.context_length = int(context_length)
        self.prediction_length = int(prediction_length)
        self.cell_token_length = int(cell_token_length)
        self.sequence_length = self.context_length + self.prediction_length
        self.samples: List[Dict[str, torch.Tensor]] = []

        for traj_idx, traj_ids in enumerate(token_ids_list):
            if len(traj_ids) < self.sequence_length:
                continue
            for start_idx in range(0, len(traj_ids) - self.sequence_length + 1, self.cell_token_length):
                seq = list(traj_ids[start_idx : start_idx + self.sequence_length])
                self.samples.append(
                    {
                        "input_ids": torch.tensor(seq, dtype=torch.long),
                        "source_trajectory_idx": torch.tensor(traj_idx, dtype=torch.long),
                        "start_token_idx": torch.tensor(start_idx, dtype=torch.long),
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


def tokenize_trajectories(
    trajectories: Sequence[Sequence[Tuple[float, ...]]],
    tokenizer,
) -> Tuple[List[List[int]], List[Dict]]:
    """Tokenize raw trajectories and prepare metadata for visualization."""
    all_token_ids: List[List[int]] = []
    trajectory_metadata: List[Dict] = []

    for trajectory_id, trajectory in enumerate(trajectories):
        points = [(float(point[0]), float(point[1])) for point in trajectory]
        token_ids = tokenizer.encode_trajectory(points)
        h3_cells = [tokenizer.latlng_to_h3(lat, lon) for lat, lon in points]
        all_token_ids.append(token_ids)
        trajectory_metadata.append(
            {
                "trajectory_id": trajectory_id,
                "coords": points,
                "h3_cells": h3_cells,
                "n_points": len(points),
                "n_tokens": len(token_ids),
            }
        )

    return all_token_ids, trajectory_metadata
