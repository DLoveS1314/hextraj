"""
evaluate —— 模型评估模块。

计算已训练模型在语料库上的损失、困惑度（Perplexity）、
Top-1 和 Top-5 准确率，以及预测序列与真实序列之间的网格距离误差。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .corpus import make_dataset, read_sequences
from .hexgrid import cell_distance
from .model import load_model
from .constraints import token_cell


def evaluate_level(
    corpus_file: str | Path,
    model_path: str | Path,
    vocab_path: str | Path,
    seq_len: int = 35,
    batch_size: int = 64,
) -> dict[str, float]:
    """在单个层级的语料库上评估模型性能。

    @param corpus_file: JSONL 语料文件路径
    @param model_path: 模型权重路径
    @param vocab_path: 词汇表路径
    @param seq_len: 上下文窗口长度
    @param batch_size: 评估批次大小
    @return 包含 loss、perplexity、top1、top5 的字典
    """
    from .corpus import load_vocab

    sequences = read_sequences(corpus_file)
    vocab = load_vocab(vocab_path)
    dataset = make_dataset(sequences, vocab, seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model = load_model(str(model_path))
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    top1 = 0
    top5 = 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * y.size(0)
            total += y.size(0)
            top = logits.topk(min(5, logits.size(-1)), dim=-1).indices
            top1 += int(top[:, :1].eq(y[:, None]).any(dim=1).sum().item())
            top5 += int(top.eq(y[:, None]).any(dim=1).sum().item())
    loss = total_loss / max(total, 1)
    return {
        "loss": loss,
        "perplexity": math.exp(min(loss, 20.0)),
        "top1": top1 / max(total, 1),
        "top5": top5 / max(total, 1),
    }


def grid_distance_mse(true_tokens: list[str], pred_tokens: list[str]) -> float:
    """计算预测令牌序列与真实令牌序列之间的网格距离均方误差（MSE）。

    只考虑能提取到有效网格 ID 的令牌对。

    @param true_tokens: 真实令牌序列
    @param pred_tokens: 预测令牌序列
    @return 网格距离 MSE，若无有效对则返回 NaN
    """
    distances: list[float] = []
    for true, pred in zip(true_tokens, pred_tokens):
        true_cell = token_cell(true)
        pred_cell = token_cell(pred)
        if true_cell is None or pred_cell is None:
            continue
        dist = cell_distance(true_cell, pred_cell)
        if dist is not None:
            distances.append(float(dist * dist))
    return sum(distances) / len(distances) if distances else float("nan")


def evaluate_all(
    corpus_dir: str | Path, models_dir: str | Path, seq_len: int = 35
) -> list[dict[str, float | int]]:
    """对所有层级逐一评估，汇总结果并保存 evaluation.json。

    @param corpus_dir: 语料库目录（含 res_*.jsonl）
    @param models_dir: 模型目录（含 res_*.pt 和对应词汇表）
    @param seq_len: 上下文窗口长度
    @return 每个层级的评估结果列表
    """
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    results: list[dict[str, float | int]] = []
    for corpus_file in sorted(Path(corpus_dir).glob("res_*.jsonl")):
        res = int(corpus_file.stem.split("_")[1])
        model_path = Path(models_dir) / f"res_{res}.pt"
        vocab_path = Path(models_dir) / f"res_{res}_vocab.json"
        if not model_path.exists() or not vocab_path.exists():
            continue
        metrics = evaluate_level(corpus_file, model_path, vocab_path, seq_len=seq_len)
        results.append({"res": res, **metrics})
    out_path = Path(models_dir) / "evaluation.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results