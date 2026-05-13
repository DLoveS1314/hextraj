"""
hexgrid —— H3 六边形网格工具模块。

封装 H3 库的常用操作：经纬度转网格 ID、父级/邻居查询、
网格距离、边界坐标、轨迹点向网格的批量映射以及最优分辨率选择。
"""

from __future__ import annotations

from collections.abc import Iterable

import h3
import numpy as np
import pandas as pd


def latlon_to_cell(lat: float, lon: float, res: int) -> str:
    """将经纬度坐标转换为指定分辨率的 H3 六边形网格 ID。

    @param lat: 纬度
    @param lon: 经度
    @param res: H3 分辨率（0-15）
    @return H3 网格 ID 字符串
    """
    return h3.latlng_to_cell(float(lat), float(lon), int(res))


def cell_parent(cell: str, parent_res: int) -> str:
    """获取指定六边形网格的父级网格 ID。

    @param cell: H3 网格 ID
    @param parent_res: 目标父级分辨率
    @return 父级网格 ID
    """
    return h3.cell_to_parent(cell, int(parent_res))


def cell_neighbors(cell: str) -> set[str]:
    """获取指定六边形网格的所有相邻网格（包括自身）的 ID 集合。

    @param cell: H3 网格 ID
    @return 网格 ID 集合
    """
    return set(h3.grid_disk(cell, 1))


def cell_distance(a: str, b: str) -> int | None:
    """计算两个 H3 网格之间的最短网格距离。

    如果网格位于不同面或距离不可计算则返回 None。

    @param a: 第一个网格 ID
    @param b: 第二个网格 ID
    @return 网格距离（步数），或 None
    """
    if a == b:
        return 0
    try:
        return int(h3.grid_distance(a, b))
    except Exception:
        return None


def cell_boundary(cell: str) -> list[tuple[float, float]]:
    """获取六边形网格的边界坐标列表。

    注意：H3 库返回的是 (lat, lon) 顺序，此处转换为 (lon, lat)。

    @param cell: H3 网格 ID
    @return 边界顶点 (lon, lat) 列表
    """
    return [(float(lon), float(lat)) for lat, lon in h3.cell_to_boundary(cell)]


def cell_center(cell: str) -> tuple[float, float]:
    """获取六边形网格的中心点坐标。

    @param cell: H3 网格 ID
    @return (lon, lat) 坐标元组
    """
    lat, lon = h3.cell_to_latlng(cell)
    return float(lon), float(lat)


def cells_for_points(df: pd.DataFrame, res: int) -> list[str]:
    """将 DataFrame 中的经纬度轨迹点批量映射为 H3 网格 ID。

    @param df: 包含 lat 和 lon 列的 DataFrame
    @param res: H3 分辨率
    @return 网格 ID 列表
    """
    return [latlon_to_cell(lat, lon, res) for lat, lon in zip(df["lat"], df["lon"])]


def compress_runs(values: Iterable[str]) -> list[str]:
    """去除连续重复值，仅保留每个连续段的第一项。

    例如 ['a','a','b','b','b','a'] -> ['a','b','a']。

    @param values: 可迭代的字符串序列
    @return 压缩后的列表
    """
    out: list[str] = []
    last: str | None = None
    for value in values:
        if value != last:
            out.append(value)
            last = value
    return out


def select_finest_resolution(
    df: pd.DataFrame,
    candidate_res: range = range(5, 10),
    target_points_per_cell: tuple[float, float] = (3.0, 4.0),
) -> int:
    """自动选择最优的最细 H3 分辨率。

    通过候选分辨率下每条轨迹段的平均每网格点数与目标值的接近程度评分。

    @param df: 轨迹 DataFrame（可含 segment_id）
    @param candidate_res: 候选分辨率范围
    @param target_points_per_cell: 期望的每网格点数范围（取均值作为目标）
    @return 最优分辨率
    """
    best_res = candidate_res.start
    best_score = float("inf")
    target = sum(target_points_per_cell) / 2.0
    grouped = list(df.groupby("segment_id" if "segment_id" in df.columns else "track_id", sort=False))
    for res in candidate_res:
        ratios: list[float] = []
        for _, seg in grouped:
            if len(seg) < 2:
                continue
            unique_cells = len(set(cells_for_points(seg, res)))
            if unique_cells:
                ratios.append(len(seg) / unique_cells)
        if not ratios:
            continue
        ratio = float(np.mean(ratios))
        score = abs(ratio - target)
        if score < best_score:
            best_score = score
            best_res = res
    return int(best_res)