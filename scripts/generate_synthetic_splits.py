#!/usr/bin/env python
"""
前置数据生成 Pipeline：生成模拟 AIS 数据 → 清洗 → 切分为 train/val/test

该脚本独立于模型训练流程运行，输出预切分的轨迹 JSON 文件供
run_training.py 加载。不再需要手动依次运行 generate_synthetic_data.py、
data_cleaner.py、tokenizer_pipeline.py。

输出:
  data/<dataset_dir>/train.json
  data/<dataset_dir>/val.json
  data/<dataset_dir>/test.json

用法:
  python scripts/generate_synthetic_splits.py --config configs/demo_config.yaml
  python scripts/generate_synthetic_splits.py --config configs/full_training_paper.yaml
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple


def make_output_dir(base_dir: str, data_cfg: Dict) -> str:
    """生成带时间戳和关键属性的输出目录名。

    示例: data/synthetic/T50_P150_2026-05-18_143052/
        T50  = 50 条轨迹
        P150 = 每条 150 个点
    """
    n_traj = int(data_cfg.get("n_trajectories", 0))
    pts_per_traj = int(data_cfg.get("points_per_trajectory", 0))
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    folder_name = f"T{n_traj}_P{pts_per_traj}_{timestamp}"
    output_dir = os.path.join(base_dir, folder_name)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

from mixtraj.config import load_config, print_config
from mixtraj.cleaner import clean_single_trajectory


def generate_base_trajectory(
    area_bounds: Tuple[float, float, float, float],
    time_interval: int,
    speed_range: Tuple[float, float],
    n_points: int,
) -> List[Dict]:
    """生成单条基础轨迹（无异常），返回 dict 列表."""
    lat_min, lon_min, lat_max, lon_max = area_bounds
    current_lat = random.uniform(lat_min, lat_max)
    current_lon = random.uniform(lon_min, lon_max)
    heading = random.uniform(0, 2 * np.pi)
    speed = random.uniform(*speed_range)

    points: List[Dict] = []
    timestamp = int(datetime.now().timestamp())

    for _ in range(n_points):
        points.append({
            "timestamp": timestamp,
            "lat": current_lat,
            "lon": current_lon,
            "sog": speed,
            "cog": float(np.degrees(heading) % 360),
        })

        speed_ms = speed * 0.514444
        delta_lat = (speed_ms * time_interval * np.cos(heading)) / 111000
        delta_lon = (speed_ms * time_interval * np.sin(heading)) / (
            111000 * np.cos(np.radians(current_lat))
        )
        current_lat += delta_lat
        current_lon += delta_lon
        timestamp += time_interval

        if not (lat_min <= current_lat <= lat_max and lon_min <= current_lon <= lon_max):
            if random.random() < 0.5:
                heading = random.uniform(0, 2 * np.pi)
            else:
                current_lat = random.uniform(lat_min, lat_max)
                current_lon = random.uniform(lon_min, lon_max)

        if random.random() < 0.1:
            heading += random.uniform(-0.5, 0.5)
            speed = random.uniform(*speed_range)

    return points


def inject_teleportation(points: List[Dict], prob: float, area_bounds: Tuple) -> None:
    """5% 概率在随机点注入 GPS 跳变."""
    if random.random() >= prob or len(points) < 3:
        return
    idx = random.randint(1, len(points) - 2)
    p = points[idx]
    p["lat"] = max(area_bounds[0], min(area_bounds[2], p["lat"] + random.uniform(0.5, 1.0)))
    p["lon"] = max(area_bounds[1], min(area_bounds[3], p["lon"] + random.uniform(0.5, 1.0)))


def inject_erratic_jumps(points: List[Dict], prob: float) -> None:
    """10% 概率注入连续抖动."""
    if random.random() >= prob or len(points) < 5:
        return
    idx = random.randint(2, len(points) - 3)
    n_jumps = random.randint(3, 5)
    for i in range(n_jumps):
        if idx + i < len(points):
            points[idx + i]["lat"] += random.uniform(-0.005, 0.005)
            points[idx + i]["lon"] += random.uniform(-0.005, 0.005)


def inject_duplicates(points: List[Dict], prob: float) -> None:
    """8% 概率注入重复时间戳."""
    if random.random() >= prob or len(points) < 3:
        return
    idx = random.randint(1, len(points) - 2)
    dup = dict(points[idx])
    dup["lat"] += random.uniform(-0.001, 0.001)
    dup["lon"] += random.uniform(-0.001, 0.001)
    points.insert(idx + 1, dup)


def inject_zero_speed(points: List[Dict], prob: float) -> None:
    """15% 概率将若干点 SOG 置零."""
    if random.random() >= prob or len(points) < 3:
        return
    n_zero = random.randint(2, 5)
    indices = random.sample(range(1, len(points) - 1), min(n_zero, len(points) - 2))
    for idx in indices:
        points[idx]["sog"] = 0.0


def generate_single_raw_trajectory(
    area_bounds: Tuple,
    time_interval: int,
    speed_range: Tuple[float, float],
    n_points: int,
    inject_anomalies: bool,
    anomaly_probs: Dict[str, float],
) -> Dict:
    """生成单条带异常注入的原始轨迹."""
    points = generate_base_trajectory(area_bounds, time_interval, speed_range, n_points)
    if inject_anomalies:
        inject_teleportation(points, anomaly_probs["teleportation"], area_bounds)
        inject_erratic_jumps(points, anomaly_probs["erratic_jumps"])
        inject_duplicates(points, anomaly_probs["duplicates"])
        inject_zero_speed(points, anomaly_probs["zero_speed"])
    mmsi = "".join([str(random.randint(0, 9)) for _ in range(9)])
    vessel_type = random.choice(["cargo", "tanker", "container", "passenger", "fishing"])
    return {"mmsi": mmsi, "vessel_type": vessel_type, "points": points}


def generate_raw_dataset(
    data_cfg: Dict,
) -> Tuple[List[Dict], Dict]:
    """生成原始轨迹数据集（带异常）。"""
    n_trajectories = int(data_cfg.get("n_trajectories", 100))
    points_per_trajectory = int(data_cfg.get("points_per_trajectory", 150))
    area_bounds = tuple(data_cfg.get("area_bounds", (48.0, -6.0, 52.0, 2.0)))
    time_interval = int(data_cfg.get("time_interval", 60))
    speed_range = (float(data_cfg.get("speed_min", 5.0)), float(data_cfg.get("speed_max", 25.0)))
    inject_anomalies = bool(data_cfg.get("inject_anomalies", True))

    anomaly_probs = {
        "teleportation": float(data_cfg.get("teleportation_prob", 0.05)),
        "erratic_jumps": float(data_cfg.get("erratic_jumps_prob", 0.10)),
        "duplicates": float(data_cfg.get("duplicates_prob", 0.08)),
        "zero_speed": float(data_cfg.get("zero_speed_prob", 0.15)),
    }

    trajectories = []
    for _ in range(n_trajectories):
        traj = generate_single_raw_trajectory(
            area_bounds, time_interval, speed_range,
            points_per_trajectory, inject_anomalies, anomaly_probs,
        )
        trajectories.append(traj)

    stats = {
        "n_trajectories": len(trajectories),
        "total_raw_points": sum(len(t["points"]) for t in trajectories),
    }
    return trajectories, stats


def clean_trajectories(trajectories: List[Dict], data_cfg: Dict) -> Tuple[List[Dict], Dict, List[Dict]]:
    """清洗所有轨迹（6 步流程），保留至少 5 个点的轨迹。返回 (cleaned, aggregate_stats, per_traj_stats)。"""
    level1_eps = float(data_cfg.get("clean_level1_eps", 10.0))
    level2_eps = float(data_cfg.get("clean_level2_eps", 0.1))
    max_speed = float(data_cfg.get("clean_max_speed", 100.0))
    min_cluster_distance = float(data_cfg.get("clean_min_cluster_distance", 15.0))

    cleaned = []
    per_traj_stats: List[Dict] = []
    total_before = 0
    total_after = 0
    step1_total = 0
    step2_total = 0
    step3_total = 0
    step4_total = 0
    step5_total = 0

    for traj in trajectories:
        try:
            result, traj_stats = clean_single_trajectory(
                traj,
                level1_eps=level1_eps,
                level2_eps=level2_eps,
                max_speed=max_speed,
                min_cluster_distance=min_cluster_distance,
            )
            if len(result["points"]) >= 5:
                cleaned.append(result)
                total_before += len(traj["points"])
                total_after += len(result["points"])
                step1_total += traj_stats.get("step1_removed", 0)
                step2_total += traj_stats.get("step2_removed", 0)
                step3_total += traj_stats.get("step3_removed", 0)
                step4_total += traj_stats.get("step4_removed", 0)
                step5_total += traj_stats.get("step5_removed", 0)
                per_traj_stats.append({
                    "mmsi": traj["mmsi"],
                    "vessel_type": traj.get("vessel_type", "unknown"),
                    "cleaning": traj_stats,
                })
        except Exception:
            continue

    stats = {
        "n_cleaned": len(cleaned),
        "n_removed": len(trajectories) - len(cleaned),
        "total_points_before": total_before,
        "total_points_after": total_after,
        "step1_removed_total": step1_total,
        "step2_removed_total": step2_total,
        "step3_removed_total": step3_total,
        "step4_removed_total": step4_total,
        "step5_removed_total": step5_total,
    }
    return cleaned, stats, per_traj_stats


def encode_h3_cells(trajectories: List[Dict]) -> List[Dict]:
    """为清洗后的每条轨迹编码 H3 cell，同时保留元数据字段。"""
    try:
        import h3 as _h3
    except ImportError:
        return [{"mmsi": t.get("mmsi", ""), "vessel_type": t.get("vessel_type", "unknown"),
                 "coords": [(p["lat"], p["lon"]) for p in t["points"]], "h3_cells": []}
                for t in trajectories]

    result = []
    for t in trajectories:
        coords = [(p["lat"], p["lon"]) for p in t["points"]]
        h3_cells = []
        for lat, lon in coords:
            try:
                h3_cells.append(_h3.latlng_to_cell(lat, lon, 10))
            except Exception:
                h3_cells.append("")
        result.append({
            "mmsi": t.get("mmsi", ""),
            "vessel_type": t.get("vessel_type", "unknown"),
            "coords": coords,
            "h3_cells": h3_cells,
        })
    return result


def split_trajectories(
    encoded: List[Dict],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """按轨迹级别切分（避免数据泄露），返回 train/val/test 列表。"""
    rng = random.Random(seed)
    indices = list(range(len(encoded)))
    rng.shuffle(indices)

    n = len(indices)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    # n_test = n - n_train - n_val

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train = [encoded[i] for i in train_idx if encoded[i]["coords"]]
    val = [encoded[i] for i in val_idx if encoded[i]["coords"]]
    test = [encoded[i] for i in test_idx if encoded[i]["coords"]]

    return train, val, test


def save_split(records: List[Dict], path: str) -> None:
    """保存切分 JSON 文件."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def print_summary(
    data_cfg: Dict,
    raw_stats: Dict,
    clean_stats: Dict,
    split_sizes: Dict[str, int],
    output_dir: str,
) -> None:
    """打印摘要. 避免 f-string  +  os.sep 路径混乱."""
    print("\n" + "=" * 60)
    print("  MixTRAJ: 前置数据切分完成")
    print("=" * 60)
    print(f"\n  配置文件:")
    print(f"      区域: {data_cfg['area_bounds']}")
    print(f"      生成: {data_cfg.get('n_trajectories')} 条, 每条 {data_cfg.get('points_per_trajectory')} 点")
    ratio_s = f"{data_cfg.get('train_ratio', 0.8)}/{data_cfg.get('val_ratio', 0.1)}/{data_cfg.get('test_ratio', 0.1)}"
    print(f"      切分比: {ratio_s}")

    print(f"\n  生成: {raw_stats['n_trajectories']} 条, {raw_stats['total_raw_points']} 点")
    print(f"  清洗: {clean_stats['n_cleaned']} 条 (移除 {clean_stats['n_removed']} 条)")
    if clean_stats.get("total_points_before", 0) > 0:
        pct = 100.0 * clean_stats["total_points_after"] / clean_stats["total_points_before"]
        print(f"      点保留: {clean_stats['total_points_after']}/{clean_stats['total_points_before']} ({pct:.1f}%)")
    print(f"\n  切分:")
    for name in ("train", "val", "test"):
        print(f"      {name}: {split_sizes.get(name, 0)} 条")
    print(f"\n  输出: {output_dir}")
    print("=" * 60)
    print(f"\n  下一步: python scripts/run_training.py --config <config>")


def main():
    parser = argparse.ArgumentParser(
        description="MixTRAJ 前置数据 Pipeline: 生成 → 清洗 → 切分 train/val/test",
    )
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="YAML/JSON 配置文件路径")
    parser.add_argument("--seed", type=int, default=None,
                        help="覆盖随机种子")
    args, remaining_args = parser.parse_known_args()

    cfg = load_config(config_path=args.config, cli_args=remaining_args)
    data_cfg = cfg.get("data", {})
    seed = args.seed if args.seed is not None else int(cfg.get("seed", data_cfg.get("seed", 42)))

    random.seed(seed)
    np.random.seed(seed)

    dataset_dir = str(data_cfg.get("dataset_dir", "data/synthetic"))
    base_dir = os.path.join(os.path.dirname(__file__), "..", dataset_dir)
    base_dir = os.path.normpath(base_dir)
    output_dir = make_output_dir(base_dir, data_cfg)

    print("=" * 60)
    print("  MixTRAJ: 前置数据 Pipeline")
    print("=" * 60)
    print_config(cfg)

    print("\n[1] 生成原始轨迹（带异常注入）...")
    trajectories, raw_stats = generate_raw_dataset(data_cfg)
    print(f"    {raw_stats['n_trajectories']} 条, {raw_stats['total_raw_points']} 点")

    print("\n[2] 清洗轨迹 (6 步流程)...")
    cleaned, clean_stats, _per_traj_clean_stats = clean_trajectories(trajectories, data_cfg)
    print(f"    保留 {clean_stats['n_cleaned']} 条 (移除 {clean_stats['n_removed']} 条)")
    if clean_stats.get("total_points_before", 0) > 0:
        pct = 100.0 * clean_stats["total_points_after"] / clean_stats["total_points_before"]
        print(f"    点: {clean_stats['total_points_after']}/{clean_stats['total_points_before']} ({pct:.1f}%)")

    print("\n[3] 编码 H3 cell...")
    encoded = encode_h3_cells(cleaned)
    print(f"    {len(encoded)} 条")

    print("\n[4] 按轨迹切分 train/val/test...")
    train_ratio = float(data_cfg.get("train_ratio", 0.8))
    val_ratio = float(data_cfg.get("val_ratio", 0.1))
    test_ratio = float(data_cfg.get("test_ratio", 0.1))
    train_records, val_records, test_records = split_trajectories(
        encoded, train_ratio, val_ratio, test_ratio, seed,
    )
    split_sizes = {"train": len(train_records), "val": len(val_records), "test": len(test_records)}
    print(f"    train: {len(train_records)}, val: {len(val_records)}, test: {len(test_records)}")

    print("\n[5] 保存 train/val/test 切分文件...")
    save_split(train_records, os.path.join(output_dir, "train.json"))
    save_split(val_records, os.path.join(output_dir, "val.json"))
    save_split(test_records, os.path.join(output_dir, "test.json"))
    print(f"    {output_dir}/train.json")
    print(f"    {output_dir}/val.json")
    print(f"    {output_dir}/test.json")

    print("\n[6] 保存原始数据 & 清洗统计...")
    # 原始轨迹（含异常注入）
    raw_path = os.path.join(output_dir, "raw_trajectories.json")
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump({"trajectories": trajectories, "config": data_cfg}, f, indent=2, ensure_ascii=False)
    print(f"    {raw_path}")

    # 清洗统计（汇总 + 逐条明细）
    clean_stats_path = os.path.join(output_dir, "cleaning_stats.json")
    clean_payload = {
        "summary": clean_stats,
        "per_trajectory": _per_traj_clean_stats,
    }
    with open(clean_stats_path, "w", encoding="utf-8") as f:
        json.dump(clean_payload, f, indent=2, ensure_ascii=False)
    print(f"    {clean_stats_path}")

    # 切分统计
    split_stats_path = os.path.join(output_dir, "split_stats.json")
    split_stats_payload = {
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "sizes": split_sizes,
    }
    with open(split_stats_path, "w", encoding="utf-8") as f:
        json.dump(split_stats_payload, f, indent=2, ensure_ascii=False)
    print(f"    {split_stats_path}")

    # 记录本次输出路径，方便训练脚本引用
    pointer_path = os.path.join(base_dir, "latest_run.txt")
    with open(pointer_path, "w", encoding="utf-8") as f:
        f.write(output_dir + "\n")
    print(f"    {pointer_path} -> {os.path.basename(output_dir)}")

    # 注册到 datalist.json，供前端下拉框选择
    data_root = os.path.dirname(os.path.normpath(base_dir))
    datalist_path = os.path.join(data_root, "datalist.json")
    try:
        if os.path.exists(datalist_path):
            with open(datalist_path, "r", encoding="utf-8") as f:
                datalist = json.load(f)
        else:
            datalist = []
    except Exception:
        datalist = []

    datalist.append({
        "name": os.path.basename(output_dir),
        "path": output_dir,
        "n_trajectories": raw_stats["n_trajectories"],
        "points_per_trajectory": int(data_cfg.get("points_per_trajectory", 0)),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    with open(datalist_path, "w", encoding="utf-8") as f:
        json.dump(datalist, f, indent=2, ensure_ascii=False)
    print(f"    Registered to {datalist_path}")

    print_summary(data_cfg, raw_stats, clean_stats, split_sizes, output_dir)


if __name__ == "__main__":
    main()