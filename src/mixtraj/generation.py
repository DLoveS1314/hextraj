"""Autoregressive generation and evaluation utilities."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    import h3
except ImportError:  # pragma: no cover
    h3 = None

from mixtraj.evaluate import evaluate_trajectory_prediction


def _apply_top_p(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return probs
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    remove_mask = cumulative > top_p
    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
    remove_mask[..., 0] = False
    sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
    filtered = torch.zeros_like(probs).scatter(-1, sorted_indices, sorted_probs)
    return filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def _grid_disk(cell: str, radius: int) -> List[str]:
    if h3 is None or not cell:
        return []
    try:
        if hasattr(h3, "grid_disk"):
            return list(h3.grid_disk(cell, radius))
        return list(h3.k_ring(cell, radius))
    except Exception:
        return []


def _candidate_sequences_for_previous_cell(tokenizer, previous_cell_ids: Sequence[int], radius: int) -> List[List[int]]:
    try:
        previous_cell = tokenizer.decode_cell_token_ids(previous_cell_ids).h3_cell
    except Exception:
        return []

    candidates = []
    for cell in _grid_disk(previous_cell, radius):
        try:
            candidates.append(tokenizer.encode_cell(cell))
        except Exception:
            pass
    return candidates


def _neighbor_allowed_token_ids(
    tokenizer,
    generated_ids: Sequence[int],
    position_in_cell: int,
    radius: Optional[int],
) -> Optional[List[int]]:
    if radius is None or radius < 0 or position_in_cell >= tokenizer.cell_token_length:
        return None

    cell_length = int(tokenizer.cell_token_length)
    current_cell_start = len(generated_ids) - position_in_cell
    previous_cell_start = current_cell_start - cell_length
    if previous_cell_start < 0:
        return None

    previous_cell_ids = generated_ids[previous_cell_start:current_cell_start]
    current_prefix = list(generated_ids[current_cell_start:])
    candidates = _candidate_sequences_for_previous_cell(tokenizer, previous_cell_ids, int(radius))
    if not candidates:
        return None

    allowed = {
        candidate[position_in_cell]
        for candidate in candidates
        if candidate[:position_in_cell] == current_prefix
    }
    return sorted(allowed) if allowed else None


@torch.no_grad()
def constrained_generate(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    num_cells: int,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 1.0,
    do_sample: bool = True,
    neighbor_radius: Optional[int] = None,
) -> torch.Tensor:
    """Generate complete H3 cells with position-specific token constraints."""
    model.eval()
    generated = input_ids.clone()
    cell_length = int(tokenizer.cell_token_length)
    max_new_tokens = int(num_cells) * cell_length
    max_seq_len = int(getattr(model, "max_seq_len", generated.shape[1] + max_new_tokens))

    for _ in range(max_new_tokens):
        model_input = generated[:, -max_seq_len:] if generated.shape[1] > max_seq_len else generated
        outputs = model(model_input)
        logits = outputs["logits"][:, -1, :] / max(float(temperature), 1e-8)

        position_in_cell = generated.shape[1] % cell_length
        generated_ids = generated[0].detach().cpu().tolist()
        neighbor_allowed_ids = _neighbor_allowed_token_ids(
            tokenizer=tokenizer,
            generated_ids=generated_ids,
            position_in_cell=position_in_cell,
            radius=neighbor_radius,
        )
        allowed_ids = neighbor_allowed_ids or tokenizer.allowed_token_ids_for_position(position_in_cell)
        mask = torch.full_like(logits, float("-inf"))
        mask[:, allowed_ids] = 0.0
        logits = logits + mask

        if top_k > 0:
            values, indices = torch.topk(logits, min(int(top_k), logits.shape[-1]))
            filtered_logits = torch.full_like(logits, float("-inf"))
            logits = filtered_logits.scatter(-1, indices, values)

        probs = F.softmax(logits, dim=-1)
        probs = _apply_top_p(probs, float(top_p))
        if do_sample:
            next_token = torch.multinomial(probs, 1)
        else:
            next_token = torch.argmax(probs, dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=-1)

    return generated


def _decode_h3_cells(tokenizer, token_ids: List[int]) -> List[str]:
    cells: List[str] = []
    for start in range(0, len(token_ids), tokenizer.cell_token_length):
        cell_ids = token_ids[start : start + tokenizer.cell_token_length]
        if len(cell_ids) != tokenizer.cell_token_length:
            continue
        try:
            cells.append(tokenizer.decode_cell_token_ids(cell_ids).h3_cell)
        except Exception:
            cells.append("")
    return cells


@torch.no_grad()
def run_inference(
    model,
    tokenizer,
    test_loader: DataLoader,
    gen_cfg: Dict,
    device: torch.device,
    context_length: int,
    num_samples: int = 5,
) -> Tuple[Dict, List[Dict]]:
    """Run constrained generation, decode trajectories, and aggregate metrics."""
    model.eval()
    all_metrics: List[Dict] = []
    sample_details: List[Dict] = []

    num_cells = int(gen_cfg.get("num_cells", 4))
    predict_len = num_cells * tokenizer.cell_token_length

    for idx, batch in enumerate(test_loader):
        if idx >= num_samples:
            break

        input_ids = batch["input_ids"].to(device)
        full_ids_cpu = input_ids.squeeze(0).cpu().tolist()
        source_trajectory_idx = int(batch.get("source_trajectory_idx", torch.tensor([-1]))[0].item())
        start_token_idx = int(batch.get("start_token_idx", torch.tensor([-1]))[0].item())

        ctx = input_ids[:, :context_length]
        gt_ids = input_ids[:, context_length:].squeeze(0).cpu().tolist()
        generated = constrained_generate(
            model=model,
            tokenizer=tokenizer,
            input_ids=ctx,
            num_cells=num_cells,
            temperature=float(gen_cfg.get("temperature", 1.0)),
            top_k=int(gen_cfg.get("top_k", 50)),
            top_p=float(gen_cfg.get("top_p", 1.0)),
            do_sample=bool(gen_cfg.get("do_sample", True)),
            neighbor_radius=gen_cfg.get("neighbor_radius"),
        )
        pred_ids = generated[0, context_length:].cpu().tolist()

        ctx_ids_cpu = ctx.squeeze(0).cpu().tolist()
        pred_traj = tokenizer.decode_token_sequence(pred_ids)
        gt_traj = tokenizer.decode_token_sequence(gt_ids)
        ctx_traj = tokenizer.decode_token_sequence(ctx_ids_cpu)
        metrics = evaluate_trajectory_prediction(pred_traj, gt_traj)
        all_metrics.append(metrics)

        full_sequence_coords = []
        for start in range(0, len(full_ids_cpu), tokenizer.cell_token_length):
            cell_ids = full_ids_cpu[start : start + tokenizer.cell_token_length]
            if len(cell_ids) != tokenizer.cell_token_length:
                continue
            try:
                decoded = tokenizer.decode_cell_token_ids(cell_ids)
                full_sequence_coords.append((float(decoded.lat), float(decoded.lon)))
            except Exception:
                pass

        sample_details.append(
            {
                "sample_id": idx,
                "source_trajectory_idx": source_trajectory_idx,
                "start_token_idx": start_token_idx,
                "full_sequence_coords": full_sequence_coords,
                "full_sequence_h3_cells": _decode_h3_cells(tokenizer, full_ids_cpu),
                "context_coords": [(float(lat), float(lon)) for lat, lon in ctx_traj],
                "predicted_coords": [(float(lat), float(lon)) for lat, lon in pred_traj],
                "ground_truth_coords": [(float(lat), float(lon)) for lat, lon in gt_traj],
                "context_h3_cells": _decode_h3_cells(tokenizer, ctx_ids_cpu),
                "predicted_h3_cells": _decode_h3_cells(tokenizer, pred_ids),
                "ground_truth_h3_cells": _decode_h3_cells(tokenizer, gt_ids),
                "metrics": {
                    "frechet_distance_m": float(metrics["frechet_distance"]),
                    "endpoint_error_m": float(metrics["endpoint_error"]),
                    "mean_distance_m": float(metrics["mean_distance"]),
                    "median_distance_m": float(metrics["median_distance"]),
                },
            }
        )

        if idx == 0:
            print(f"\n    Sample {idx + 1}:")
            print(f"      Fréchet distance:  {metrics['frechet_distance']:.2f} m")
            print(f"      Endpoint error:    {metrics['endpoint_error']:.2f} m")
            print(f"      Mean distance:     {metrics['mean_distance']:.2f} m")
            print(f"      Median distance:   {metrics['median_distance']:.2f} m")

    avg_metrics: Dict = {"n_samples": len(all_metrics)}
    if not all_metrics:
        return avg_metrics, sample_details

    for key in all_metrics[0]:
        values = [metrics[key] for metrics in all_metrics]
        avg_metrics[f"avg_{key}"] = float(np.mean(values))
        avg_metrics[f"std_{key}"] = float(np.std(values))
    return avg_metrics, sample_details
