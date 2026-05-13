"""
model —— 轨迹 LSTM 语言模型定义。

包含 TrajectoryLSTM（嵌入层 + LSTM + 线性输出头）和
模型配置数据类 ModelConfig，以及模型加载工具。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    """LSTM 语言模型的超参数配置。

    @param vocab_size: 词汇表大小
    @param embedding_dim: 嵌入向量维度
    @param hidden_dim: LSTM 隐藏层维度
    @param num_layers: LSTM 层数
    @param dropout: Dropout 比率
    @param pad_id: 填充令牌的 ID（嵌入层 padding_idx）
    """

    vocab_size: int
    embedding_dim: int = 50
    hidden_dim: int = 50
    num_layers: int = 2
    dropout: float = 0.2
    pad_id: int = 0

    def to_dict(self) -> dict[str, int | float]:
        """将配置转为字典（用于序列化保存）。"""
        return asdict(self)


class TrajectoryLSTM(nn.Module):
    """基于 LSTM 的轨迹语言模型。

    输入：形状 (batch, seq_len) 的整数令牌 ID 张量。
    输出：形状 (batch, vocab_size) 的 logits 张量，
          表示每个令牌作为下一个令牌的未归一化分数。

    @param config: ModelConfig 配置对象
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim, padding_idx=config.pad_id)
        lstm_dropout = config.dropout if config.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.output = nn.Linear(config.hidden_dim, config.vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """前向传播：令牌 ID -> 嵌入 -> LSTM -> Dropout -> 线性输出。

        @param tokens: 形状 (batch, seq_len) 的输入张量
        @return 形状 (batch, vocab_size) 的 logits
        """
        embedded = self.embedding(tokens)
        out, _ = self.lstm(embedded)
        last = self.dropout(out[:, -1, :])
        return self.output(last)


def load_model(path: str, map_location: str | torch.device = "cpu") -> TrajectoryLSTM:
    """从保存的 checkpoint 加载模型。

    @param path: .pt 文件路径
    @param map_location: 设备映射（默认 CPU）
    @return 加载并切换为 eval 模式的 TrajectoryLSTM 实例
    """
    payload = torch.load(path, map_location=map_location)
    config = ModelConfig(**payload["config"])
    model = TrajectoryLSTM(config)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model