"""
predict —— 多层级轨迹预测模块。

接收一段观测到的轨迹点，加载所有层级的已训练模型，
从粗到细逐层进行自回归外推预测。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from .constraints import filter_and_select, token_cell
from .corpus import invert_vocab, load_vocab
from .encode import EOS, LOS, encode_segment
from .model import load_model


def _topk(
    model,
    vocab: dict[str, int],
    id_to_token: dict[int, str],
    history: list[str],
    seq_len: int,
    top_k: int,
) -> list[tuple[str, float]]:
    """从模型获取下一个令牌的 Top-K 预测及其对数概率。

    @param model: LSTM 模型
    @param vocab: 词汇表（令牌->ID）
    @param id_to_token: 逆向词汇表（ID->令牌）
    @param history: 当前历史令牌列表
    @param seq_len: 上下文窗口长度
    @param top_k: 返回的候选数
    @return [(令牌, 对数概率), ...] 列表
    """
    pad_id = vocab["<pad>"]
    unk_id = vocab["<unk>"]
    ids = [vocab.get(token, unk_id) for token in history[-seq_len:]]
    if len(ids) < seq_len:
        ids = [pad_id] * (seq_len - len(ids)) + ids
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        logits = model(x)
        log_probs = torch.log_softmax(logits, dim=-1)[0]
        values, indices = torch.topk(log_probs, min(top_k, log_probs.numel()))
    return [(id_to_token[int(idx)], float(value)) for value, idx in zip(values, indices)]


def load_level_assets(models_dir: str | Path) -> dict[int, dict[str, object]]:
    """加载指定目录下所有层级的模型、词汇表和逆向词汇表。

    @param models_dir: 模型目录路径
    @return {分辨率: {model, vocab, id_to_token}} 映射
    """
    assets: dict[int, dict[str, object]] = {}
    for model_path in sorted(Path(models_dir).glob("res_*.pt")):
        res = int(model_path.stem.split("_")[1])
        vocab_path = model_path.with_name(f"res_{res}_vocab.json")
        vocab = load_vocab(vocab_path)
        assets[res] = {"model": load_model(str(model_path)), "vocab": vocab, "id_to_token": invert_vocab(vocab)}
    return assets


def observed_sequences(df: pd.DataFrame, levels: list[int]) -> dict[int, list[str]]:
    """将观测到的轨迹点编码为各层级的令牌历史序列（不包括 <eos>）。

    @param df: 观测到的轨迹点 DataFrame
    @param levels: 分辨率列表
    @return {分辨率: [令牌列表]} 映射
    """
    return {res: encode_segment(df, res)[:-1] for res in levels}


def predict_level(
    history: list[str],
    model,
    vocab: dict[str, int],
    id_to_token: dict[int, str],
    steps: int,
    seq_len: int = 35,
    top_k: int = 5,
    parent_predictions: list[str] | None = None,
    parent_res: int | None = None,
) -> list[str]:
    """对单个分辨率层级进行自回归预测。

    每一步使用 Top-K + 约束筛选选择下一个令牌，
    直到达到 steps 步或遇到 <eos>/<los>。

    @param history: 该层级的历史令牌序列
    @param model: LSTM 模型
    @param vocab: 词汇表
    @param id_to_token: 逆向词汇表
    @param steps: 最大预测步数
    @param seq_len: 上下文窗口长度
    @param top_k: 每步候选数
    @param parent_predictions: 父层级的预测结果（用于层级约束）
    @param parent_res: 父层级分辨率
    @return 预测的令牌列表
    """
    predicted: list[str] = []
    current = list(history)
    for step in range(steps):
        top = _topk(model, vocab, id_to_token, current, seq_len=seq_len, top_k=top_k)
        parent_token = None
        if parent_predictions and parent_res is not None:
            parent_token = parent_predictions[min(step // 3, len(parent_predictions) - 1)]
        next_token = filter_and_select(current[-1] if current else None, top, parent_token, parent_res)
        predicted.append(next_token)
        current.append(next_token)
        if next_token in {EOS, LOS}:
            break
    return predicted


def predict_multilevel(
    observed_points: pd.DataFrame,
    models_dir: str | Path,
    steps: int = 50,
    seq_len: int = 35,
    top_k: int = 5,
) -> dict[int, list[str]]:
    """多层级轨迹预测：从粗到细逐层预测。

    较粗层级的步数较少（steps / 3^(层级差)），
    每个层级利用上一层的预测结果进行空间约束。

    @param observed_points: 观测到的轨迹点 DataFrame
    @param models_dir: 模型目录路径
    @param steps: 最细层级的预测步数
    @param seq_len: 上下文窗口长度
    @param top_k: 每步 Top-K 候选数
    @return {分辨率: [预测令牌列表]} 映射
    """
    assets = load_level_assets(models_dir)
    levels = sorted(assets)
    if not levels:
        raise ValueError(f"No trained models found in {models_dir}")
    histories = observed_sequences(observed_points, levels)
    predictions: dict[int, list[str]] = {}
    for idx, res in enumerate(levels):
        asset = assets[res]
        parent_predictions = predictions[levels[idx - 1]] if idx > 0 else None
        parent_res = levels[idx - 1] if idx > 0 else None
        # 较粗层级的步数按 3^(层级差) 缩小，至少保留 1 步
        level_steps = max(1, steps // (3 ** (levels[-1] - res))) if res != levels[-1] else steps
        predictions[res] = predict_level(
            histories.get(res, []),
            asset["model"],
            asset["vocab"],
            asset["id_to_token"],
            steps=level_steps,
            seq_len=seq_len,
            top_k=top_k,
            parent_predictions=parent_predictions,
            parent_res=parent_res,
        )
    return predictions


def predict_track_from_file(
    input_path: str | Path,
    track_id: str,
    models_dir: str | Path,
    steps: int,
    observed_points: int = 30,
    seq_len: int = 35,
    top_k: int = 5,
) -> tuple[pd.DataFrame, dict[int, list[str]]]:
    """从文件中读取轨迹数据，对指定 track_id 进行多层级预测。

    @param input_path: 轨迹 CSV 路径
    @param track_id: 要预测的轨迹 ID
    @param models_dir: 模型目录
    @param steps: 预测步数
    @param observed_points: 用作观测的轨迹点数量
    @param seq_len: 上下文窗口长度
    @param top_k: 每步候选数
    @return (完整轨迹 DataFrame, {分辨率: [预测令牌]})
    """
    df = pd.read_csv(input_path, parse_dates=["timestamp"])
    track = df.loc[df["track_id"].astype(str) == str(track_id)].sort_values("timestamp")
    if track.empty:
        raise ValueError(f"track_id not found: {track_id}")
    observed = track.head(observed_points).copy()
    predictions = predict_multilevel(observed, models_dir, steps=steps, seq_len=seq_len, top_k=top_k)
    return track, predictions


def write_predictions(predictions: dict[int, list[str]], path: str | Path) -> None:
    """将预测结果保存为 JSON 文件。

    @param predictions: {分辨率: [令牌列表]}
    @param path: 输出路径
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")


def finest_predicted_cells(predictions: dict[int, list[str]]) -> list[str]:
    """从预测结果中提取最细层级的网格 ID 列表（去除特殊令牌）。

    @param predictions: {分辨率: [令牌列表]}
    @return 最细层级的网格 ID 列表
    """
    if not predictions:
        return []
    finest = max(predictions)
    return [cell for token in predictions[finest] if (cell := token_cell(token)) is not None]