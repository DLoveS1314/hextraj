"""
visualize —— 可视化模块。

提供轨迹预测结果的可视化（真实轨迹 + 观测点 + 预测六边形网格）
以及训练历史曲线的绘制。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Polygon

from .hexgrid import cell_boundary


def plot_prediction(track: pd.DataFrame, predicted_cells: list[str], out: str | Path) -> None:
    """绘制轨迹预测结果。

    使用 Matplotlib 绘制轨迹的真实路径、观测点以及预测的六边形网格区域。

    @param track: 完整的轨迹 DataFrame
    @param predicted_cells: 预测的 H3 六边形网格 ID 列表
    @param out: 输出图片路径
    """
    fig, ax = plt.subplots(figsize=(9, 6))
    if not track.empty:
        ax.plot(track["lon"], track["lat"], color="#1f77b4", linewidth=1.6, label="true trajectory")
        observed = track.head(min(30, len(track)))
        ax.scatter(observed["lon"], observed["lat"], s=10, color="#2ca02c", label="observed")
    for cell in predicted_cells:
        boundary = cell_boundary(cell)
        patch = Polygon(boundary, closed=True, facecolor="#ff7f0e", edgecolor="#d35400", alpha=0.35)
        ax.add_patch(patch)
    if predicted_cells:
        ax.plot([], [], color="#ff7f0e", linewidth=8, alpha=0.35, label="predicted hex cells")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.legend(loc="best")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.25)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_history(history_path: str | Path, out: str | Path) -> None:
    """绘制训练与验证集的困惑度曲线。

    @param history_path: 训练历史 JSON 文件路径
    @param out: 输出图片路径
    """
    import json

    history = json.loads(Path(history_path).read_text(encoding="utf-8"))
    epochs = [row["epoch"] for row in history]
    train = [row["train_perplexity"] for row in history]
    val = [row["val_perplexity"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, train, label="train")
    ax.plot(epochs, val, label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("perplexity")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.25)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)