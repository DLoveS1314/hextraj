"""
corpus —— 语料库加载与 PyTorch 数据集封装模块。

提供序列读取、词汇表构建、编码转换以及用于语言模型训练/评估的
TrajectoryLanguageDataset。数据集将每个位置之前的上下文窗口
作为输入 x，当前位置的网格令牌作为预测目标 y。
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .encode import EOS, LOS, PAD, UNK


SPECIAL_TOKENS = [PAD, UNK, LOS, EOS]


def read_sequences(path: str | Path) -> list[list[str]]:
    """从 JSONL 文件读取令牌序列列表。

    每行一个 JSON 数组，代表一条轨迹的令牌序列。

    @param path: JSONL 文件路径
    @return 令牌序列列表
    """
    sequences: list[list[str]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                sequences.append(json.loads(line))
    return sequences


def build_vocab(sequences: list[list[str]]) -> dict[str, int]:
    """从令牌序列集合构建词汇表（令牌到 ID 的映射）。

    首先插入特殊令牌，然后按首次出现顺序为其他令牌分配 ID。

    @param sequences: 令牌序列列表
    @return {令牌: ID} 映射
    """
    vocab = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}
    for seq in sequences:
        for token in seq:
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def invert_vocab(token_to_id: dict[str, int]) -> dict[int, str]:
    """反转词汇表，生成 ID 到令牌的映射。

    @param token_to_id: {令牌: ID} 映射
    @return {ID: 令牌} 映射
    """
    return {idx: token for token, idx in token_to_id.items()}


def save_vocab(vocab: dict[str, int], path: str | Path) -> None:
    """将词汇表保存为 JSON 文件。

    @param vocab: {令牌: ID} 映射
    @param path: 输出路径
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")


def load_vocab(path: str | Path) -> dict[str, int]:
    """从 JSON 文件加载词汇表。

    @param path: 词汇表 JSON 路径
    @return {令牌: ID} 映射
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def encode_sequences(sequences: list[list[str]], token_to_id: dict[str, int]) -> list[list[int]]:
    """将令牌序列列表转换为整数 ID 序列列表。

    词汇表中不存在的令牌使用 <unk> 的 ID 代替。

    @param sequences: 令牌序列列表
    @param token_to_id: 令牌到 ID 的映射
    @return 整数 ID 序列列表
    """
    unk_id = token_to_id[UNK]
    return [[token_to_id.get(token, unk_id) for token in seq] for seq in sequences]


class TrajectoryLanguageDataset(Dataset):
    """轨迹语言模型数据集。

    将每个序列转换为多个 (上下文, 目标) 样本。
    对于序列中位置 target_pos，取前 seq_len 个令牌作为上下文 x，
    当前位置的令牌作为目标 y，不足 seq_len 时左侧用 <pad> 填充。

    @param sequences: 整数 ID 序列列表
    @param seq_len: 上下文窗口长度
    @param pad_id: 填充令牌的 ID
    """

    def __init__(self, sequences: list[list[int]], seq_len: int, pad_id: int = 0):
        self.samples: list[tuple[list[int], int]] = []
        self.seq_len = int(seq_len)
        self.pad_id = int(pad_id)
        for seq in sequences:
            if len(seq) < 2:
                continue
            for target_pos in range(1, len(seq)):
                start = max(0, target_pos - self.seq_len)
                x = seq[start:target_pos]
                if len(x) < self.seq_len:
                    x = [self.pad_id] * (self.seq_len - len(x)) + x
                self.samples.append((x, seq[target_pos]))

    def __len__(self) -> int:
        """返回数据集中样本的总数。"""
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """返回第 idx 个样本的 (上下文张量, 目标张量)。"""
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def make_dataset(sequences: list[list[str]], vocab: dict[str, int], seq_len: int) -> TrajectoryLanguageDataset:
    """便捷函数：传入令牌序列和词汇表，一步构造数据集。

    @param sequences: 令牌序列列表
    @param vocab: 词汇表
    @param seq_len: 上下文窗口长度
    @return TrajectoryLanguageDataset 实例
    """
    return TrajectoryLanguageDataset(encode_sequences(sequences, vocab), seq_len, pad_id=vocab[PAD])