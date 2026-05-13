"""
encode —— 轨迹的 H3 多层级编码模块。

将清洗后的轨迹数据编码为令牌序列。每个停留在一个六边形网格内的
连续段编码为一个令牌，格式为 "cell_id|入边序号|出边序号"。
同时支持多分辨率编码，生成层级语料库。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pyproj import Transformer
from shapely.geometry import LineString

from .hexgrid import cell_boundary, cells_for_points, select_finest_resolution

LOS = "<los>"
EOS = "<eos>"
PAD = "<pad>"
UNK = "<unk>"


def estimate_time_window(df: pd.DataFrame, res: int) -> float:
    """估算轨迹在给定分辨率下平均在每个网格内的停留时长。

    统计每条轨迹段的每个网格停留时间，取平均值作为采样窗口参考。

    @param df: 轨迹 DataFrame
    @param res: H3 分辨率
    @return 平均停留时长（秒）
    """
    durations: list[float] = []
    group_col = "segment_id" if "segment_id" in df.columns else "track_id"
    for _, seg in df.groupby(group_col, sort=False):
        seg = seg.sort_values("timestamp")
        if len(seg) < 2:
            continue
        cells = cells_for_points(seg, res)
        start = 0
        for i in range(1, len(cells) + 1):
            if i == len(cells) or cells[i] != cells[start]:
                t0 = pd.Timestamp(seg.iloc[start]["timestamp"])
                t1 = pd.Timestamp(seg.iloc[i - 1]["timestamp"])
                dt = max((t1 - t0).total_seconds(), 0.0)
                if dt > 0:
                    durations.append(dt)
                start = i
    if durations:
        return float(sum(durations) / len(durations))
    if "time_delta" in df.columns and df["time_delta"].gt(0).any():
        return float(df.loc[df["time_delta"].gt(0), "time_delta"].mean())
    return 30.0


def _local_transformer(points: pd.DataFrame) -> Transformer:
    """以轨迹点集的中心为原点创建局部 Azimuthal Equidistant 投影转换器。

    用于在二维平面上精确计算轨迹线与六边形边界的交点。

    @param points: 一段轨迹点 DataFrame
    @return pyproj Transformer 对象
    """
    lon0 = float(points["lon"].mean())
    lat0 = float(points["lat"].mean())
    proj = f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs"
    return Transformer.from_crs("EPSG:4326", proj, always_xy=True)


def _project_line(coords: list[tuple[float, float]], transformer: Transformer) -> LineString:
    """将经纬度坐标序列投影到局部平面坐标系中，构造 Shapely LineString。

    @param coords: (lon, lat) 坐标列表
    @param transformer: 坐标转换器
    @return 投影后的 LineString
    """
    xs, ys = transformer.transform([c[0] for c in coords], [c[1] for c in coords])
    return LineString(list(zip(xs, ys)))


def compute_entry_exit_edges(points: pd.DataFrame, cell: str) -> tuple[int, int]:
    """计算轨迹段进入和离开六边形网格时所穿越的边序号（1-6）。

    通过将轨迹线与六边形边界的每个边求交，按沿轨迹线的距离排序。

    @param points: 一段轨迹点 DataFrame（停留在一个网格内）
    @param cell: 六边形网格 ID
    @return (入边序号, 出边序号)，若无有效交点则返回 (0, 0)
    """
    if len(points) < 2:
        return 0, 0
    coords = list(zip(points["lon"].astype(float), points["lat"].astype(float)))
    if len(set(coords)) < 2:
        return 0, 0
    transformer = _local_transformer(points)
    track_line = _project_line(coords, transformer)
    boundary = cell_boundary(cell)
    hits: list[tuple[float, int]] = []
    for idx in range(6):
        edge_coords = [boundary[idx], boundary[(idx + 1) % 6]]
        edge_line = _project_line(edge_coords, transformer)
        inter = track_line.intersection(edge_line)
        if inter.is_empty:
            continue
        geoms = getattr(inter, "geoms", [inter])
        for geom in geoms:
            point = geom.centroid
            distance_along = track_line.project(point)
            hits.append((distance_along, idx + 1))
    if not hits:
        return 0, 0
    hits.sort(key=lambda item: item[0])
    return hits[0][1], hits[-1][1]


def encode_segment(segment: pd.DataFrame, res: int, delta_t: float | None = None) -> list[str]:
    """将一条轨迹段编码为令牌序列。

    按连续网格段逐段编码，每个令牌包含网格 ID、入边和出边序号，
    尾部追加 <eos>。

    @param segment: 一条轨迹段的 DataFrame
    @param res: H3 分辨率
    @param delta_t: 时间窗口（未使用，仅作为元数据保留）
    @return 令牌字符串列表
    """
    del delta_t
    segment = segment.sort_values("timestamp").reset_index(drop=True)
    if len(segment) < 2:
        return [EOS]
    cells = cells_for_points(segment, res)
    tokens: list[str] = []
    start = 0
    for i in range(1, len(cells) + 1):
        if i == len(cells) or cells[i] != cells[start]:
            cell = cells[start]
            points = segment.iloc[start:i]
            in_edge, out_edge = compute_entry_exit_edges(points, cell)
            tokens.append(f"{cell}|{in_edge}|{out_edge}")
            start = i
    tokens.append(EOS)
    return tokens


def encode_multilevel(df: pd.DataFrame, finest_res: int, top_res: int) -> dict[int, list[list[str]]]:
    """对数据集进行多分辨率编码，生成每个级别的令牌序列集合。

    同一轨迹的连续段之间使用 <los>（loss of signal）而非 <eos> 分隔。

    @param df: 清洗后的轨迹 DataFrame
    @param finest_res: 最细分辨率
    @param top_res: 最粗分辨率（顶层）
    @return 映射 {分辨率: [令牌序列列表]}
    """
    levels: dict[int, list[list[str]]] = {}
    group_col = "segment_id" if "segment_id" in df.columns else "track_id"
    for res in range(int(top_res), int(finest_res) + 1):
        sequences: list[list[str]] = []
        for _, track in df.groupby("track_id", sort=False):
            track_segments = list(track.groupby(group_col, sort=False))
            for seg_idx, (_, segment) in enumerate(track_segments):
                seq = encode_segment(segment, res, estimate_time_window(segment, res))
                if seg_idx < len(track_segments) - 1 and seq and seq[-1] == EOS:
                    seq[-1] = LOS
                sequences.append(seq)
        levels[res] = sequences
    return levels


def write_corpus(
    input_path: str | Path,
    out_dir: str | Path,
    top_res: int,
    finest_res: int | str = "auto",
) -> dict[str, object]:
    """从预处理后的 CSV 读入数据，生成多层级编码语料库并写入磁盘。

    @param input_path: 预处理后的 CSV 路径
    @param out_dir: 语料库输出目录
    @param top_res: 最粗分辨率
    @param finest_res: 最细分辨率（"auto" 表示自动选择）
    @return 元数据字典
    """
    df = pd.read_csv(input_path, parse_dates=["timestamp"])
    if finest_res == "auto":
        finest = select_finest_resolution(df, range(top_res, 10))
    else:
        finest = int(finest_res)
    levels = encode_multilevel(df, finest_res=finest, top_res=top_res)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"top_res": int(top_res), "finest_res": int(finest), "levels": list(levels)}
    for res, sequences in levels.items():
        with (out / f"res_{res}.jsonl").open("w", encoding="utf-8") as f:
            for seq in sequences:
                f.write(json.dumps(seq, ensure_ascii=False) + "\n")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta