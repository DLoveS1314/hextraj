"""
preprocess —— 轨迹数据预处理模块。

提供数据加载、运动特征衍生、Z-Score 异常检测、
时间间隙分割与轨迹清洗功能。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"track_id", "timestamp", "lon", "lat"}


def load_tracks(path: str | Path) -> pd.DataFrame:
    """从 CSV 读取轨迹数据并完成基础校验与类型转换。

    检查必需列是否存在，将 timestamp 转为 datetime，缺失的可选列填充 NaN。

    @param path: CSV 文件路径
    @return 排序后的 DataFrame
    """
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    for col in ["speed", "heading", "altitude"]:
        if col not in df.columns:
            df[col] = np.nan
    return df.sort_values(["track_id", "timestamp"]).reset_index(drop=True)


def _bearing_delta(values: pd.Series) -> pd.Series:
    """计算航向角序列的循环差值（处理 0/360 边界）。

    @param values: 航向角 Series
    @return 相邻点间的航向角变化绝对值
    """
    delta = values.diff().abs()
    return pd.concat([delta, 360.0 - delta], axis=1).min(axis=1)


def add_motion_features(df: pd.DataFrame) -> pd.DataFrame:
    """为轨迹数据添加时间差、推导速度、航向变化等运动特征。

    @param df: 原始轨迹 DataFrame
    @return 新增了运动特征列的 DataFrame
    """
    df = df.sort_values(["track_id", "timestamp"]).copy()
    grouped = df.groupby("track_id", sort=False)
    df["time_delta"] = grouped["timestamp"].diff().dt.total_seconds().fillna(0.0)
    lon_delta = grouped["lon"].diff().fillna(0.0) * 92_000.0
    lat_delta = grouped["lat"].diff().fillna(0.0) * 111_000.0
    dist = np.sqrt(lon_delta * lon_delta + lat_delta * lat_delta)
    df["derived_speed"] = dist / df["time_delta"].replace(0.0, np.nan)
    df["derived_speed"] = df["derived_speed"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if "heading" in df.columns:
        df["heading_delta"] = grouped["heading"].transform(_bearing_delta).fillna(0.0)
    else:
        df["heading_delta"] = 0.0
    return df


def mark_outliers(df: pd.DataFrame, z_threshold: float = 3.0) -> pd.DataFrame:
    """基于 Z-Score 标记速度、高度、时间差等特征中的异常点。

    每个特征列计算标准分数，任一特征超过阈值则标记为异常。
    轨迹的第一个点始终不被标记为异常。

    @param df: 已包含运动特征的 DataFrame
    @param z_threshold: Z 分数阈值（默认 3.0）
    @return 新增 is_outlier 列的 DataFrame
    """
    df = df.copy()
    candidates = ["speed", "altitude", "time_delta", "derived_speed", "heading_delta"]
    z_cols: list[str] = []
    for col in candidates:
        values = pd.to_numeric(df[col], errors="coerce")
        std = values.std(skipna=True)
        if not std or np.isnan(std):
            df[f"z_{col}"] = 0.0
        else:
            df[f"z_{col}"] = ((values - values.mean(skipna=True)) / std).fillna(0.0)
        z_cols.append(f"z_{col}")
    df["is_outlier"] = df[z_cols].abs().gt(z_threshold).any(axis=1)
    first_points = df.groupby("track_id", sort=False).head(1).index
    df.loc[first_points, "is_outlier"] = False
    return df


def split_segments(df: pd.DataFrame, max_gap_seconds: int = 600) -> pd.DataFrame:
    """根据时间间隙将轨迹切分为多个子段。

    时间差超过阈值的相邻点之间作为分段边界，生成 segment_id。

    @param df: 包含 time_delta 列的 DataFrame
    @param max_gap_seconds: 最大允许间隙（秒）
    @return 新增 segment_id 列的 DataFrame
    """
    df = df.copy()
    df["is_gap"] = df["time_delta"].gt(max_gap_seconds)
    local_segment = df.groupby("track_id", sort=False)["is_gap"].cumsum().astype(int)
    df["segment_id"] = df["track_id"].astype(str) + "_S" + local_segment.astype(str).str.zfill(3)
    return df


def clean_tracks(
    df: pd.DataFrame, z_threshold: float = 3.0, max_gap_seconds: int = 600, drop_outliers: bool = True
) -> pd.DataFrame:
    """完整的轨迹清洗流程：衍生特征 -> 标记异常 -> 可选剔除 -> 分段。

    @param df: 原始轨迹 DataFrame
    @param z_threshold: Z-Score 异常阈值
    @param max_gap_seconds: 分段最大间隔（秒）
    @param drop_outliers: 是否剔除异常点
    @return 清洗后的 DataFrame
    """
    df = add_motion_features(df)
    df = mark_outliers(df, z_threshold=z_threshold)
    if drop_outliers:
        df = df.loc[~df["is_outlier"]].copy()
        df = add_motion_features(df)
    return split_segments(df, max_gap_seconds=max_gap_seconds).reset_index(drop=True)


def preprocess_file(
    input_path: str | Path,
    output_path: str | Path,
    z_threshold: float = 3.0,
    max_gap_seconds: int = 600,
) -> pd.DataFrame:
    """从文件读入轨迹数据，执行清洗后写出到 CSV。

    @param input_path: 输入 CSV 路径
    @param output_path: 输出 CSV 路径
    @param z_threshold: Z-Score 异常阈值
    @param max_gap_seconds: 分段最大间隔（秒）
    @return 清洗后的 DataFrame
    """
    df = clean_tracks(load_tracks(input_path), z_threshold=z_threshold, max_gap_seconds=max_gap_seconds)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["timestamp"] = out["timestamp"].astype(str)
    out.to_csv(output_path, index=False)
    return df