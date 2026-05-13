"""
synthetic —— 合成轨迹数据生成模块。

提供多种运动模式（直线、S 形弯、徘徊）的轨迹生成，
并支持添加噪声、异常点和时间戳间隙，用于测试下游流水线。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticConfig:
    """合成轨迹生成器的配置参数。

    @param n_tracks: 生成的轨迹数量
    @param min_points: 每条轨迹的最小轨迹点数
    @param max_points: 每条轨迹的最大轨迹点数
    @param seed: 随机种子
    @param start_lon: 起点的经度范围下限
    @param end_lon: 终点的经度范围上限
    @param start_lat: 起点的纬度范围下限
    @param end_lat: 终点的纬度范围上限
    @param interval_seconds: 采样间隔（秒）
    @param anomaly_rate: 异常点比例
    @param gap_rate: 时间间隙比例
    """
    n_tracks: int = 300
    min_points: int = 120
    max_points: int = 320
    seed: int = 42
    start_lon: float = 121.0
    end_lon: float = 127.0
    start_lat: float = 34.0
    end_lat: float = 37.0
    interval_seconds: int = 30
    anomaly_rate: float = 0.01
    gap_rate: float = 0.02


def _heading(lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """计算轨迹点序列的航向角（度）。

    @param lons: 经度数组
    @param lats: 纬度数组
    @return 每个点的航向角（0-360 度）
    """
    dx = np.gradient(lons)
    dy = np.gradient(lats)
    return (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0


def _speed(lons: np.ndarray, lats: np.ndarray, interval_seconds: int) -> np.ndarray:
    """计算轨迹点序列的瞬时速度（m/s）。

    在中纬度地区使用粗略的度-米换算，对合成数据足够精确。

    @param lons: 经度数组
    @param lats: 纬度数组
    @param interval_seconds: 时间间隔（秒）
    @return 每个点的瞬时速度
    """
    dx = np.gradient(lons) * 92_000.0
    dy = np.gradient(lats) * 111_000.0
    return np.sqrt(dx * dx + dy * dy) / max(interval_seconds, 1)


def _line_track(rng: np.random.Generator, n: int, cfg: SyntheticConfig) -> tuple[np.ndarray, np.ndarray]:
    """生成一条近似直线的轨迹。

    从起点区域随机选取起点，终点区域随机选取终点，然后线性插值。

    @param rng: NumPy 随机数生成器
    @param n: 轨迹点数
    @param cfg: 合成配置
    @return (lons, lats) 元组
    """
    lon0 = rng.uniform(cfg.start_lon, cfg.start_lon + 1.0)
    lat0 = rng.uniform(cfg.start_lat, cfg.end_lat - 0.5)
    lon1 = rng.uniform(cfg.end_lon - 1.2, cfg.end_lon)
    lat1 = np.clip(lat0 + rng.uniform(-0.6, 1.0), cfg.start_lat, cfg.end_lat)
    t = np.linspace(0.0, 1.0, n)
    lons = lon0 + (lon1 - lon0) * t
    lats = lat0 + (lat1 - lat0) * t
    return lons, lats


def _s_turn_track(rng: np.random.Generator, n: int, cfg: SyntheticConfig) -> tuple[np.ndarray, np.ndarray]:
    """生成一条 S 形弯曲线轨迹。

    在直线轨迹的基础上叠加正弦波动。

    @param rng: NumPy 随机数生成器
    @param n: 轨迹点数
    @param cfg: 合成配置
    @return (lons, lats) 元组
    """
    lons, lats = _line_track(rng, n, cfg)
    t = np.linspace(0.0, 1.0, n)
    amp = rng.uniform(0.12, 0.35)
    lats = lats + amp * np.sin(2.0 * np.pi * (2.0 * t + rng.random()))
    return lons, np.clip(lats, cfg.start_lat, cfg.end_lat)


def _loiter_track(rng: np.random.Generator, n: int, cfg: SyntheticConfig) -> tuple[np.ndarray, np.ndarray]:
    """生成一条包含徘徊段的轨迹（前往->绕圈->离开）。

    @param rng: NumPy 随机数生成器
    @param n: 轨迹点数
    @param cfg: 合成配置
    @return (lons, lats) 元组
    """
    n1 = max(10, n // 3)
    n2 = max(15, n // 3)
    if n1 + n2 >= n:
        n1 = max(2, n // 3)
        n2 = max(2, n // 3)
    n3 = max(2, n - n1 - n2)
    n2 = n - n1 - n3
    entry_lon = rng.uniform(cfg.start_lon, cfg.start_lon + 0.8)
    entry_lat = rng.uniform(cfg.start_lat, cfg.start_lat + 0.8)
    center_lon = rng.uniform(122.0, 124.0)
    center_lat = rng.uniform(35.0, 36.4)
    exit_lon = rng.uniform(125.0, cfg.end_lon)
    exit_lat = np.clip(center_lat + rng.uniform(-0.2, 0.7), cfg.start_lat, cfg.end_lat)

    t1 = np.linspace(0.0, 1.0, n1, endpoint=False)
    lon1 = entry_lon + (center_lon - entry_lon) * t1
    lat1 = entry_lat + (center_lat - entry_lat) * t1

    theta = np.linspace(0.0, rng.uniform(1.25, 2.2) * 2.0 * np.pi, n2, endpoint=False)
    lon2 = center_lon + rng.uniform(0.18, 0.35) * np.cos(theta)
    lat2 = center_lat + rng.uniform(0.12, 0.28) * np.sin(theta)

    t3 = np.linspace(0.0, 1.0, n3)
    lon3 = lon2[-1] + (exit_lon - lon2[-1]) * t3
    lat3 = lat2[-1] + (exit_lat - lat2[-1]) * t3
    return np.concatenate([lon1, lon2, lon3]), np.concatenate([lat1, lat2, lat3])


def _make_one_track(rng: np.random.Generator, track_idx: int, cfg: SyntheticConfig) -> pd.DataFrame:
    """生成一条完整的合成轨迹（含噪声、异常点、时间间隙）。

    @param rng: NumPy 随机数生成器
    @param track_idx: 轨迹索引，用于生成 track_id 和偏移时间戳
    @param cfg: 合成配置
    @return 包含该轨迹所有点的 DataFrame
    """
    n = int(rng.integers(cfg.min_points, cfg.max_points + 1))
    mode = rng.choice(["line", "s_turn", "loiter"], p=[0.35, 0.30, 0.35])
    if mode == "line":
        lons, lats = _line_track(rng, n, cfg)
    elif mode == "s_turn":
        lons, lats = _s_turn_track(rng, n, cfg)
    else:
        lons, lats = _loiter_track(rng, n, cfg)

    lons = lons + rng.normal(0.0, 0.01, size=n)
    lats = lats + rng.normal(0.0, 0.01, size=n)
    headings = _heading(lons, lats)
    speeds = _speed(lons, lats, cfg.interval_seconds) * rng.uniform(0.85, 1.15)
    altitude = rng.uniform(5_000.0, 10_000.0) + rng.normal(0.0, 180.0, size=n)

    timestamps = pd.date_range(
        "2024-01-01", periods=n, freq=f"{cfg.interval_seconds}s"
    ) + pd.to_timedelta(track_idx * 2, unit="h")

    # 按概率插入时间间隙：将某一段的时间戳整体向后偏移
    if rng.random() < cfg.gap_rate * 5.0:
        gap_at = int(rng.integers(n // 4, n * 3 // 4))
        timestamps = timestamps.to_series().reset_index(drop=True)
        timestamps.loc[gap_at:] += pd.to_timedelta(cfg.interval_seconds * 25, unit="s")
        timestamps = pd.DatetimeIndex(timestamps)

    # 按概率注入异常点：对随机选取的点大幅增加坐标偏移和速度
    n_anom = max(0, int(n * cfg.anomaly_rate))
    if n_anom:
        candidate_idx = np.arange(5, max(6, n - 5))
        idx = rng.choice(candidate_idx, size=min(n_anom, len(candidate_idx)), replace=False)
        n_anom = len(idx)
        lons[idx] += rng.normal(0.4, 0.15, size=n_anom)
        lats[idx] += rng.normal(0.4, 0.15, size=n_anom)
        speeds[idx] *= rng.uniform(3.0, 6.0, size=n_anom)

    return pd.DataFrame(
        {
            "track_id": f"T{track_idx:04d}",
            "timestamp": timestamps.astype(str),
            "lon": lons,
            "lat": np.clip(lats, cfg.start_lat - 0.2, cfg.end_lat + 0.2),
            "speed": speeds,
            "heading": headings,
            "altitude": altitude,
        }
    )


def generate_synthetic_tracks(config: SyntheticConfig) -> pd.DataFrame:
    """根据配置批量生成所有合成轨迹并合并为单个 DataFrame。

    @param config: 合成配置
    @return 全部轨迹点的 DataFrame
    """
    rng = np.random.default_rng(config.seed)
    frames = [_make_one_track(rng, i, config) for i in range(config.n_tracks)]
    return pd.concat(frames, ignore_index=True)


def write_synthetic_tracks(out: str | Path, config: SyntheticConfig) -> pd.DataFrame:
    """生成合成轨迹并保存为 CSV 文件。

    @param out: 输出的 CSV 路径
    @param config: 合成配置
    @return 写入文件的 DataFrame
    """
    df = generate_synthetic_tracks(config)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df