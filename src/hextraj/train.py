"""
train —— LSTM 语言模型训练模块。

支持单分辨率层级训练和全层级批量训练。
训练完成后保存模型权重、词汇表和训练历史。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from .corpus import build_vocab, make_dataset, read_sequences, save_vocab
from .encode import PAD
from .model import ModelConfig, TrajectoryLSTM


def _run_epoch(
    model: TrajectoryLSTM,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, float, float]:
    """运行一个 epoch 的训练或验证。

    @param model: LSTM 模型
    @param loader: 数据加载器
    @param criterion: 损失函数
    @param optimizer: 优化器（None 表示验证模式）
    @param device: 计算设备
    @return (平均损失, Top-1 准确率, Top-5 准确率)
    """
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total = 0
    top1 = 0
    top5 = 0
    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += float(loss.item()) * y.size(0)
            total += y.size(0)
            top = logits.topk(min(5, logits.size(-1)), dim=-1).indices
            top1 += int(top[:, :1].eq(y[:, None]).any(dim=1).sum().item())
            top5 += int(top.eq(y[:, None]).any(dim=1).sum().item())
    if total == 0:
        return float("inf"), 0.0, 0.0
    return total_loss / total, top1 / total, top5 / total


def train_one_level(
    corpus_file: str | Path,
    out_dir: str | Path,
    res: int,
    seq_len: int = 35,
    batch_size: int = 20,
    embedding_dim: int = 50,
    hidden_dim: int = 50,
    num_layers: int = 2,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
    epochs: int = 5,
    device_name: str | None = None,
) -> dict[str, object]:
    """在单个分辨率层级上训练 LSTM 语言模型。

    @param corpus_file: 该层级的 JSONL 语料文件
    @param out_dir: 输出目录
    @param res: 当前层级分辨率
    @param seq_len: 上下文窗口长度
    @param batch_size: 批次大小
    @param embedding_dim: 嵌入维度
    @param hidden_dim: 隐藏层维度
    @param num_layers: LSTM 层数
    @param dropout: Dropout 比率
    @param learning_rate: 学习率
    @param epochs: 训练轮数
    @param device_name: 设备名称（如 "cuda:0"），None 则自动选择
    @return 训练结果（包含模型路径、词汇表路径、最终指标）
    """
    sequences = read_sequences(corpus_file)
    if len(sequences) < 2:
        raise ValueError(f"Not enough sequences in {corpus_file}")
    train_seq, val_seq = train_test_split(sequences, test_size=0.2, random_state=42)
    vocab = build_vocab(train_seq)
    train_ds = make_dataset(train_seq, vocab, seq_len)
    val_ds = make_dataset(val_seq, vocab, seq_len)
    if len(train_ds) == 0:
        raise ValueError(f"No training samples in {corpus_file}")

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    config = ModelConfig(
        vocab_size=len(vocab),
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        pad_id=vocab[PAD],
    )
    model = TrajectoryLSTM(config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False) if len(val_ds) else None

    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        train_loss, train_top1, train_top5 = _run_epoch(model, train_loader, criterion, optimizer, device)
        if val_loader is not None:
            val_loss, val_top1, val_top5 = _run_epoch(model, val_loader, criterion, None, device)
        else:
            val_loss, val_top1, val_top5 = train_loss, train_top1, train_top5
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "train_perplexity": math.exp(min(train_loss, 20.0)),
                "train_top1": train_top1,
                "train_top5": train_top5,
                "val_loss": val_loss,
                "val_perplexity": math.exp(min(val_loss, 20.0)),
                "val_top1": val_top1,
                "val_top5": val_top5,
            }
        )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vocab_path = out / f"res_{res}_vocab.json"
    model_path = out / f"res_{res}.pt"
    history_path = out / f"res_{res}_history.json"
    save_vocab(vocab, vocab_path)
    torch.save({"config": config.to_dict(), "state_dict": model.cpu().state_dict()}, model_path)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {
        "res": res,
        "model_path": str(model_path),
        "vocab_path": str(vocab_path),
        "history_path": str(history_path),
        "final": history[-1],
    }


def train_all_levels(corpus_dir: str | Path, out_dir: str | Path, **kwargs: object) -> list[dict[str, object]]:
    """对所有分辨率层级依次训练模型，并生成 manifest.json。

    @param corpus_dir: 语料库目录（含 res_*.jsonl 文件）
    @param out_dir: 模型输出目录
    @param kwargs: 传递给 train_one_level 的额外参数
    @return 各层级训练结果列表
    """
    corpus_dir = Path(corpus_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []
    for corpus_file in sorted(corpus_dir.glob("res_*.jsonl")):
        res = int(corpus_file.stem.split("_")[1])
        results.append(train_one_level(corpus_file, out_dir, res=res, **kwargs))
    manifest = out_dir / "manifest.json"
    manifest.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results