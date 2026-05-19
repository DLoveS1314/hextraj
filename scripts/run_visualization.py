#!/usr/bin/env python
"""
MixTRAJ 可视化生成脚本

从训练日志和预测结果生成全面的可视化图表：

1. 训练曲线 (loss / LR / perplexity / grad_norm)
2. 预测轨迹对比图 (context + predicted vs ground truth)
3. H3 格子轨迹图（显示 H3 hex 边界）
4. 评估指标汇总 (Fréchet / ADE / FDE bar chart)
5. 误差分布 (histogram + CDF + box plot)
6. 空间误差热力图
7. 指标随时间变化图

用法:
  # 从 run_training.py 目录运行实验的可视化:
  python scripts/run_visualization.py --output-dir outputs/run_42_1778761087

  # 也可以在 run_training.py 中自动调用
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

# matplotlib 必须提前设置 backend，在任何 pyplot 导入之前
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# cartopy — 懒加载，仅在需要时导入（放在具体函数内部）
# from matplotlib.patches import Polygon  # 不再需要，改用 shapely.geometry.Polygon


# ======================================================================
#  H3 hex 边界绘制（不依赖 h3_boundary 的内置 API）
# ======================================================================

def _get_h3_hex_boundary(h3_cell: str) -> Optional[List[Tuple[float, float]]]:
    """
    获取 H3 cell 的六边形顶点（经纬度）。

    使用 h3.cell_to_boundary() 获取顶点的 (lat, lon) 列表。
    如果输入无效或失败，返回 None。
    """
    try:
        import h3 as _h3
        # 确保输入是有效 H3 cell
        if not _h3.is_valid_cell(h3_cell):
            return None
        boundary = _h3.cell_to_boundary(h3_cell)
        # boundary 返回 [(lat, lon), ...] 逆时针排列, 首尾闭合
        return [(float(lat), float(lon)) for lat, lon in boundary]
    except Exception:
        return None


def _is_valid_h3(cell: str) -> bool:
    """检查 H3 cell 字符串是否有效"""
    try:
        import h3 as _h3
        return bool(_h3.is_valid_cell(cell) if hasattr(_h3, "is_valid_cell") else True)
    except Exception:
        return False


# ======================================================================
#  日志读取
# ======================================================================

def load_training_metrics(metrics_log_dir: str, experiment_name: str) -> Optional[Dict]:
    """从 Printer 保存的 metrics JSON 加载训练指标"""
    path = os.path.join(metrics_log_dir, f"metrics_{experiment_name}.json")
    if not os.path.isfile(path):
        # 尝试通配: 目录下所有 metrics_*.json
        candidates = [f for f in os.listdir(metrics_log_dir) if f.startswith("metrics_") and f.endswith(".json")]
        if not candidates:
            print(f"  [WARN] 未找到训练指标数据: {path}")
            return None
        path = os.path.join(metrics_log_dir, sorted(candidates)[-1])
        print(f"  [INFO] 自动选择指标文件: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_inference_samples(samples_path: str) -> Optional[List[Dict]]:
    """从推理样本 JSON 文件加载详细预测数据"""
    if not os.path.isfile(samples_path):
        print(f"  [WARN] 未找到推理样本数据: {samples_path}")
        return None
    with open(samples_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset_trajectories(dataset_path: str) -> Optional[List[Dict]]:
    """加载完整原始/模拟数据集的 H3 轨迹路径。"""
    if not os.path.isfile(dataset_path):
        print(f"  [WARN] 未找到完整数据集 H3 路径: {dataset_path}")
        return None
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ======================================================================
#  图 1: 训练曲线 (四合一)
# ======================================================================

def plot_training_curves(metrics_data: Dict, save_path: str) -> None:
    """
    绘制训练曲线面板:
    - Loss 曲线
    - Learning Rate 曲线
    - Perplexity 曲线
    - Gradient Norm 曲线
    """
    steps_list = [m["step"] for m in metrics_data.get("training_steps", [])]
    losses = [m["loss"] for m in metrics_data.get("training_steps", [])]
    lrs = [m["learning_rate"] for m in metrics_data.get("training_steps", [])]
    grad_norms = [m["grad_norm"] for m in metrics_data.get("training_steps", [])]

    if not steps_list:
        print("  [WARN] 无训练步骤数据可绘图")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("MixTRAJ Training Curves", fontsize=16, fontweight="bold")

    # Loss
    ax = axes[0, 0]
    ax.plot(steps_list, losses, color="#E74C3C", linewidth=1.5, label="Train Loss")
    vsteps = [v["step"] for v in metrics_data.get("validation", [])]
    vloss = [v["loss"] for v in metrics_data.get("validation", [])]
    if vsteps:
        ax.plot(vsteps, vloss, "o--", color="#C0392B", linewidth=1.5, markersize=6, label="Val Loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training / Validation Loss")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Learning Rate
    ax = axes[0, 1]
    ax.plot(steps_list, lrs, color="#3498DB", linewidth=1.5)
    ax.set_xlabel("Step")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    # Perplexity
    ax = axes[1, 0]
    ppl = [math.exp(max(l, 1e-8)) for l in losses]
    ax.plot(steps_list, ppl, color="#9B59B6", linewidth=1.5)
    ax.set_xlabel("Step")
    ax.set_ylabel("Perplexity")
    ax.set_title("Perplexity (exp(Loss))")
    ax.grid(True, alpha=0.3)

    # Grad Norm
    ax = axes[1, 1]
    ax.plot(steps_list, grad_norms, color="#27AE60", linewidth=1.5)
    ax.set_xlabel("Step")
    ax.set_ylabel("Gradient Norm")
    ax.set_title("Gradient Norm")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] 训练曲线: {save_path}")


# ======================================================================
#  图 2: 预测轨迹对比图
# ======================================================================

def plot_trajectory_comparison(sample_details: List[Dict], save_path: str) -> None:
    """
    绘制预测 vs 真实轨迹对比图。

    每个子图显示:
    - Context 轨迹 (绿色)
    - Predicted 轨迹 (红色虚线)
    - Ground Truth 轨迹 (蓝色点线)
    - 标注 start/end 点和指标
    """
    n = len(sample_details)
    if n == 0:
        return

    cols = min(2, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 5 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    colors = {
        "context": "#2ECC71",
        "predicted": "#E74C3C",
        "ground_truth": "#3498DB",
    }

    for idx, sample in enumerate(sample_details):
        if idx >= len(axes):
            break
        ax = axes[idx]

        ctx = np.array(sample["context_coords"]) if sample.get("context_coords") else np.zeros((0, 2))
        pred = np.array(sample["predicted_coords"]) if sample.get("predicted_coords") else np.zeros((0, 2))
        gt = np.array(sample["ground_truth_coords"]) if sample.get("ground_truth_coords") else np.zeros((0, 2))

        # Context
        if len(ctx) > 0:
            ax.plot(ctx[:, 1], ctx[:, 0], "o-", color=colors["context"],
                    linewidth=2, markersize=3, label="Context", alpha=0.7)

        # Predicted
        if len(pred) > 0:
            ax.plot(pred[:, 1], pred[:, 0], "s--", color=colors["predicted"],
                    linewidth=2, markersize=4, label="Predicted", alpha=0.8)
            ax.scatter(pred[0, 1], pred[0, 0], color=colors["predicted"],
                       s=120, zorder=5, marker="s", edgecolors="black")

        # Ground truth
        if len(gt) > 0:
            ax.plot(gt[:, 1], gt[:, 0], "^:", color=colors["ground_truth"],
                    linewidth=2, markersize=4, label="Ground Truth", alpha=0.8)
            ax.scatter(gt[0, 1], gt[0, 0], color=colors["ground_truth"],
                       s=120, zorder=5, marker="^", edgecolors="black")

        # 指标
        m = sample.get("metrics", {})
        title = f"Sample {sample.get('sample_id', idx)}"
        if m:
            title += f"\nFD={m.get('frechet_distance_m', 0):.0f}m | EE={m.get('endpoint_error_m', 0):.0f}m"

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)

    # 隐藏空子图
    for idx in range(n, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] 轨迹对比图: {save_path}")


# ======================================================================
#  图 3: H3 格子轨迹图 (cartopy 坐标系)
# ======================================================================

def _plot_h3_cells_on_ax(
    ax,
    h3_cells: List[str],
    edge_color: str,
    face_color: str,
    alpha: float,
    linewidth: float = 0.8,
    display_resolution: int = 6,
) -> None:
    """
    在 cartopy GeoAxes 上绘制 H3 六边形格子。

    将每个 H3 cell 的边界投影到 PlateCarree 坐标系后绘制 Polygon。
    """
    import cartopy.crs as ccrs
    import h3 as _h3
    from shapely.geometry import Polygon as ShapelyPolygon

    display_cells = []
    for cell_str in h3_cells:
        if not cell_str or not _is_valid_h3(cell_str):
            continue
        try:
            cell_res = _h3.get_resolution(cell_str)
            draw_cell = _h3.cell_to_parent(cell_str, display_resolution) if cell_res > display_resolution else cell_str
        except Exception:
            draw_cell = cell_str
        display_cells.append(draw_cell)

    for cell_str in sorted(set(display_cells)):
        boundary = _get_h3_hex_boundary(cell_str)
        if boundary and len(boundary) >= 3:
            # Shapely polygon with (lon, lat) order for cartopy
            verts = [(lon, lat) for lat, lon in boundary]
            poly = ShapelyPolygon(verts)
            ax.add_geometries(
                [poly],
                crs=ccrs.PlateCarree(),
                facecolor=face_color,
                edgecolor=edge_color,
                alpha=alpha,
                linewidth=linewidth,
            )


def _get_trajectory_extent(
    sample_details: List[Dict],
    max_samples: int = 3,
) -> Tuple[float, float, float, float]:
    """计算轨迹的经纬度范围，加边距"""
    all_lons: List[float] = []
    all_lats: List[float] = []
    for s in sample_details[:max_samples]:
        for key in ("context_coords", "predicted_coords", "ground_truth_coords"):
            for lat, lon in s.get(key, []):
                all_lats.append(lat)
                all_lons.append(lon)
    if not all_lons:
        return (-6, 2, 48, 52)
    lon_min, lon_max = min(all_lons), max(all_lons)
    lat_min, lat_max = min(all_lats), max(all_lats)
    margin_lon = max((lon_max - lon_min) * 0.15, 0.05)
    margin_lat = max((lat_max - lat_min) * 0.15, 0.05)
    return (lon_min - margin_lon, lon_max + margin_lon,
            lat_min - margin_lat, lat_max + margin_lat)


def _get_sample_extent_from_h3_and_coords(sample: Dict, display_resolution: int = 6) -> Tuple[float, float, float, float]:
    """
    为单个样本计算局部地图范围。

    关键修复：不要用多个样本的全局范围。模型早期预测可能跳到很远，
    如果用全局 extent，resolution=10 的 H3 六角格会缩小到几乎不可见。
    这里优先使用本样本所有 H3 六角格边界计算 extent，保证六角格可见。
    """
    lons: List[float] = []
    lats: List[float] = []

    import h3 as _h3

    for cell_key in ("full_sequence_h3_cells", "context_h3_cells", "predicted_h3_cells", "ground_truth_h3_cells"):
        for cell in sample.get(cell_key, []):
            if not cell or not _is_valid_h3(cell):
                continue
            try:
                cell_res = _h3.get_resolution(cell)
                cell = _h3.cell_to_parent(cell, display_resolution) if cell_res > display_resolution else cell
            except Exception:
                pass
            boundary = _get_h3_hex_boundary(cell)
            if not boundary:
                continue
            for lat, lon in boundary:
                lats.append(lat)
                lons.append(lon)

    # fallback：如果 cell 无效，用中心点坐标
    if not lons:
        for coord_key in ("full_sequence_coords", "context_coords", "predicted_coords", "ground_truth_coords"):
            for lat, lon in sample.get(coord_key, []):
                lats.append(lat)
                lons.append(lon)

    if not lons:
        return (-6, 2, 48, 52)

    lon_min, lon_max = min(lons), max(lons)
    lat_min, lat_max = min(lats), max(lats)
    # H3 res10 很小，边距不能按全局过大；但也要给轨迹标记留空间
    margin_lon = max((lon_max - lon_min) * 0.25, 0.002)
    margin_lat = max((lat_max - lat_min) * 0.25, 0.002)
    return (lon_min - margin_lon, lon_max + margin_lon,
            lat_min - margin_lat, lat_max + margin_lat)


def plot_h3_grid_trajectory(sample_details: List[Dict], save_path: str, max_samples: int = 3,
                            display_resolution: int = 6) -> None:
    """
    在 cartopy 带经纬度网格的地图上绘制 H3 六角格轨迹图。

    每个子图包含:
    - PlateCarree 投影地图，带 coastlines 和 gridlines
    - Context H3 六角格（绿色填充）+ 轨迹连线
    - Predicted H3 六角格（红色填充）+ 轨迹连线
    - Ground Truth H3 六角格（蓝色填充）+ 轨迹连线
    - 图例和指标标注
    """
    # lazy import cartopy
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    if not sample_details:
        return

    n_show = min(max_samples, len(sample_details))

    fig, axes = plt.subplots(1, n_show, figsize=(7 * n_show, 6),
                             subplot_kw={"projection": ccrs.PlateCarree()})
    if n_show == 1:
        axes = [axes]

    color_map = {
        "full_sequence": "#7F8C8D",
        "context": "#2ECC71",
        "predicted": "#E74C3C",
        "ground_truth": "#3498DB",
    }

    for idx in range(n_show):
        ax = axes[idx]
        sample = sample_details[idx]

        # ---- 设置地图范围 ----
        extent = _get_sample_extent_from_h3_and_coords(sample, display_resolution=display_resolution)
        ax.set_extent(extent, crs=ccrs.PlateCarree())

        # ---- 添加海岸线 ----
        try:
            ax.add_feature(cfeature.COASTLINE, linewidth=0.8, alpha=0.7)
            ax.add_feature(cfeature.LAKES, alpha=0.3, edgecolor="gray", linewidth=0.5)
            ax.add_feature(cfeature.RIVERS, alpha=0.3, linewidth=0.5)
            ax.add_feature(cfeature.BORDERS, linewidth=0.5, alpha=0.4, linestyle=":")
        except Exception:
            pass  # 如果自然地球数据不可用，跳过

        # ---- 添加经纬网格线 ----
        gl = ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=True,
            linewidth=0.5,
            color="gray",
            alpha=0.5,
            linestyle="--",
        )
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": 8}
        gl.ylabel_style = {"size": 8}

        # ---- 绘制 H3 六角格 ----
        groups = [
            ("full_sequence_h3_cells", "full_sequence", "Full Test Sequence H3"),
            ("context_h3_cells", "context", "Context H3"),
            ("predicted_h3_cells", "predicted", "Predicted H3"),
            ("ground_truth_h3_cells", "ground_truth", "GT H3"),
        ]
        for cell_key, color_key, _label in groups:
            cells = sample.get(cell_key, [])
            if cells:
                valid_cells = [c for c in cells if c and _is_valid_h3(c)]
                print(f"  [DEBUG] sample {sample.get('sample_id', idx)} {cell_key}: {len(valid_cells)} valid H3 cells; drawing parent hexes at res {display_resolution}")
                # 用更高透明度和更粗边界，确保 res10 六角格在图中可见
                _plot_h3_cells_on_ax(
                    ax, valid_cells,
                    edge_color=color_map[color_key],
                    face_color=color_map[color_key],
                    alpha=0.35,
                    linewidth=1.8,
                    display_resolution=display_resolution,
                )

        # ---- 绘制轨迹连线 ----
        traj_keys = [
            ("full_sequence_coords", "Full Test Seq", color_map["full_sequence"], ".-", 1.5),
            ("context_coords", "Context", color_map["context"], "o-", 2),
            ("predicted_coords", "Predicted", color_map["predicted"], "s--", 2),
            ("ground_truth_coords", "GT", color_map["ground_truth"], "^:", 2),
        ]
        for coord_key, label, color, style, lw in traj_keys:
            coords = sample.get(coord_key, [])
            if coords:
                pts = np.array(coords)
                ax.plot(pts[:, 1], pts[:, 0], style, color=color,
                        linewidth=lw, markersize=5, label=label,
                        alpha=0.9, transform=ccrs.PlateCarree())
                # 标记起点
                ax.scatter(pts[0, 1], pts[0, 0],
                           color=color, s=100, zorder=5,
                           edgecolors="black", linewidths=1,
                           transform=ccrs.PlateCarree())

        # ---- 图例与标题 ----
        m = sample.get("metrics", {})
        title = f"Sample {sample.get('sample_id', idx)}"
        if m:
            title += (f"\nFD={m.get('frechet_distance_m', 0):.0f}m | "
                      f"EE={m.get('endpoint_error_m', 0):.0f}m")
        title += f"\nH3 display res={display_resolution} (source res=10)"
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(loc="best", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] H3 格子轨迹图 (cartopy): {save_path}")


def plot_original_dataset_h3_paths(dataset_trajectories: List[Dict], save_path: str,
                                   max_trajectories: int = 20,
                                   display_resolution: int = 6) -> None:
    """
    绘制完整原始/模拟数据集的 H3 格子路径。

    这张图用于回答“原始数据完整轨迹经过了哪些 H3 格子”。
    和 h3_grid_trajectory.png 不同，它不是只画测试样本，而是从
    dataset_trajectories.json 中读取完整轨迹路径。
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    if not dataset_trajectories:
        return

    shown = dataset_trajectories[:max_trajectories]
    all_lons: List[float] = []
    all_lats: List[float] = []
    for traj in shown:
        for lat, lon in traj.get("coords", []):
            all_lats.append(lat)
            all_lons.append(lon)
    if not all_lons:
        return

    lon_min, lon_max = min(all_lons), max(all_lons)
    lat_min, lat_max = min(all_lats), max(all_lats)
    margin_lon = max((lon_max - lon_min) * 0.1, 0.05)
    margin_lat = max((lat_max - lat_min) * 0.1, 0.05)
    extent = (lon_min - margin_lon, lon_max + margin_lon,
              lat_min - margin_lat, lat_max + margin_lat)

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    try:
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8, alpha=0.7)
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, alpha=0.4, linestyle=":")
    except Exception:
        pass
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.5, color="gray", alpha=0.5, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False

    # 汇总所有完整轨迹经过的 H3 cell，并用 parent res 画成可见六角格
    all_cells: List[str] = []
    for traj in shown:
        all_cells.extend([c for c in traj.get("h3_cells", []) if c])
    _plot_h3_cells_on_ax(
        ax,
        all_cells,
        edge_color="#1F618D",
        face_color="#5DADE2",
        alpha=0.28,
        linewidth=1.2,
        display_resolution=display_resolution,
    )

    # 叠加完整轨迹中心线
    cmap = plt.cm.get_cmap("tab20", len(shown))
    for i, traj in enumerate(shown):
        coords = traj.get("coords", [])
        if not coords:
            continue
        pts = np.array(coords)
        ax.plot(pts[:, 1], pts[:, 0], "-", color=cmap(i), linewidth=1.0,
                alpha=0.8, transform=ccrs.PlateCarree())

    ax.set_title(
        f"Original Dataset Complete H3 Grid Paths (first {len(shown)} trajectories, display res={display_resolution})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] 原始数据完整 H3 格子路径图: {save_path}")


# ======================================================================
#  图 4: 评估指标汇总柱状图
# ======================================================================

def plot_metrics_summary(sample_details: List[Dict], save_path: str) -> None:
    """
    绘制所有测试样本的评估指标柱状图。

    每个样本显示：
    - Fréchet Distance
    - Endpoint Error
    - Mean Distance
    """
    if not sample_details:
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    n = len(sample_details)
    x = np.arange(n)
    width = 0.25

    fd = [s["metrics"]["frechet_distance_m"] for s in sample_details]
    ee = [s["metrics"]["endpoint_error_m"] for s in sample_details]
    md = [s["metrics"]["mean_distance_m"] for s in sample_details]

    ax.bar(x - width, fd, width, label="Fréchet Distance", color="#E74C3C", alpha=0.8)
    ax.bar(x, ee, width, label="Endpoint Error", color="#3498DB", alpha=0.8)
    ax.bar(x + width, md, width, label="Mean Distance", color="#2ECC71", alpha=0.8)

    ax.set_xlabel("Sample")
    ax.set_ylabel("Distance (m)")
    ax.set_title("Prediction Metrics per Sample")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s.get("sample_id", i)) for i, s in enumerate(sample_details)])
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] 指标汇总图: {save_path}")


# ======================================================================
#  图 5: 误差分布 (直方图 + CDF + 箱线图)
# ======================================================================

def plot_error_distribution(sample_details: List[Dict], save_path: str) -> None:
    """
    绘制误差分布图:
    - 直方图 (Histogram)
    - 累积分布函数 (CDF)
    - 箱线图 (Box Plot)
    """
    if not sample_details:
        return

    # 收集所有样本的逐点误差
    all_errors = []
    for s in sample_details:
        pred = np.array(s.get("predicted_coords", []))
        gt = np.array(s.get("ground_truth_coords", []))
        if len(pred) == 0 or len(gt) == 0:
            continue
        min_len = min(len(pred), len(gt))
        for i in range(min_len):
            # Haversine-style: use Euclidean on lat/lon as proxy (degrees)
            d = np.sqrt((pred[i, 0] - gt[i, 0]) ** 2 + (pred[i, 1] - gt[i, 1]) ** 2)
            # Convert degrees to approximate meters (1 deg ~ 111km)
            d_m = d * 111000
            all_errors.append(d_m)

    if not all_errors:
        print("  [WARN] 无误差数据")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Histogram
    ax = axes[0]
    ax.hist(all_errors, bins=50, color="#3498DB", alpha=0.7, edgecolor="white")
    mean_err = np.mean(all_errors)
    median_err = np.median(all_errors)
    ax.axvline(mean_err, color="#E74C3C", linestyle="--", linewidth=2,
               label=f"Mean: {mean_err:.0f}m")
    ax.axvline(median_err, color="#27AE60", linestyle="--", linewidth=2,
               label=f"Median: {median_err:.0f}m")
    ax.set_xlabel("Error (m)")
    ax.set_ylabel("Frequency")
    ax.set_title("Error Distribution (Histogram)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # CDF
    ax = axes[1]
    sorted_err = np.sort(all_errors)
    cdf = np.arange(1, len(sorted_err) + 1) / len(sorted_err)
    ax.plot(sorted_err, cdf, color="#9B59B6", linewidth=2)
    for pct in [0.5, 0.9, 0.95]:
        idx = int(pct * len(sorted_err))
        ax.axhline(pct, color="gray", linestyle="--", alpha=0.5)
        ax.annotate(f"{pct*100:.0f}%={sorted_err[min(idx, len(sorted_err)-1)]:.0f}m",
                    xy=(sorted_err[min(idx, len(sorted_err)-1)], pct),
                    xytext=(5, -5), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Error (m)")
    ax.set_ylabel("Cumulative Probability")
    ax.set_title("Cumulative Distribution Function (CDF)")
    ax.grid(True, alpha=0.3)

    # Box Plot
    ax = axes[2]
    bp = ax.boxplot(all_errors, vert=True, patch_artist=True)
    bp["boxes"][0].set_facecolor("#3498DB")
    bp["boxes"][0].set_alpha(0.7)
    ax.set_ylabel("Error (m)")
    ax.set_title("Error Distribution (Box Plot)")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] 误差分布图: {save_path}")


# ======================================================================
#  图 6: 空间误差热力图 (cartopy + H3 六角格)
# ======================================================================

def _h3_cell_to_latlng(h3_cell: str) -> Optional[Tuple[float, float]]:
    """获取 H3 cell 的中心经纬度"""
    try:
        import h3 as _h3
        if not _h3.is_valid_cell(h3_cell):
            return None
        lat, lon = _h3.cell_to_latlng(h3_cell)
        return float(lat), float(lon)
    except Exception:
        return None


def _collect_cell_to_point_map(
    sample_details: List[Dict],
    display_resolution: int = 6,
) -> Tuple[Dict[str, float], Dict[str, int], List[Tuple[float, float]]]:
    """
    收集每个 H3 cell 及其对应的逐点误差。

    遍历所有样本:
    - 对于每对 (predicted coord, ground truth coord):
      - 找到 predicted coord 对应的 H3 cell（通过 h3.latlng_to_cell）
      - 计算误差
      - 累加该 cell 的误差总和与计数
    - 返回: {h3_cell: total_error}, {h3_cell: count}, [all_coords]

    这样最终热力图的单位是 H3 六角格，而不是矩形网格。
    """
    import h3 as _h3

    cell_error_sum: Dict[str, float] = {}
    cell_count: Dict[str, int] = {}
    all_coords: List[Tuple[float, float]] = []

    for s in sample_details:
        pred = s.get("predicted_coords", [])
        gt = s.get("ground_truth_coords", [])
        min_len = min(len(pred), len(gt))
        for i in range(min_len):
            lat_p, lon_p = pred[i]
            lat_g, lon_g = gt[i]
            # 用预测点所在的 H3 cell 作为空间网格单元
            try:
                source_cell = _h3.latlng_to_cell(lat_p, lon_p, 10)
                cell = _h3.cell_to_parent(source_cell, display_resolution)
            except Exception:
                continue
            # 误差（米）
            d_deg = np.sqrt((lat_p - lat_g) ** 2 + (lon_p - lon_g) ** 2)
            d_m = float(d_deg * 111000.0)
            cell_error_sum[cell] = cell_error_sum.get(cell, 0.0) + d_m
            cell_count[cell] = cell_count.get(cell, 0) + 1
            all_coords.append((lat_p, lon_p))

    return cell_error_sum, cell_count, all_coords


def plot_spatial_error_heatmap(sample_details: List[Dict], save_path: str,
                               display_resolution: int = 6) -> None:
    """
    在 cartopy 地图上用 H3 六角格绘制空间误差热力图。

    每个有误差数据的 H3 六角格:
    - 颜色 = 该格子内所有预测点的平均误差（米）
    - 每个 hex 格子的误差计算基于格子内的所有点
    """
    # lazy import cartopy
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    if not sample_details:
        return

    cell_error_sum, cell_count, all_coords = _collect_cell_to_point_map(
        sample_details,
        display_resolution=display_resolution,
    )

    if not cell_error_sum:
        print("  [WARN] 无空间误差数据")
        return

    # 计算每个 H3 cell 的平均误差
    cell_avg_error: Dict[str, float] = {}
    for cell in cell_error_sum:
        cell_avg_error[cell] = cell_error_sum[cell] / max(cell_count[cell], 1)

    if not all_coords:
        return

    lats = [c[0] for c in all_coords]
    lons = [c[1] for c in all_coords]
    lon_min, lon_max = min(lons), max(lons)
    lat_min, lat_max = min(lats), max(lats)

    margin_lon = max((lon_max - lon_min) * 0.15, 0.05)
    margin_lat = max((lat_max - lat_min) * 0.15, 0.05)
    extent = (lon_min - margin_lon, lon_max + margin_lon,
              lat_min - margin_lat, lat_max + margin_lat)

    # ---- 绘制 cartopy 地图 ----
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    # 海岸线
    try:
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8, alpha=0.7)
        ax.add_feature(cfeature.LAKES, alpha=0.2, edgecolor="gray", linewidth=0.5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, alpha=0.3, linestyle=":")
    except Exception:
        pass

    # 经纬网格
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.5, color="gray", alpha=0.4, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False

    # ---- 绘制 H3 六角格（误差着色） ----
    from shapely.geometry import Polygon as ShapelyPolygon

    errors_list = list(cell_avg_error.values())
    vmin, vmax = min(errors_list), max(errors_list) if errors_list else (0, 1)

    for cell_str, avg_err in cell_avg_error.items():
        boundary = _get_h3_hex_boundary(cell_str)
        if not boundary or len(boundary) < 3:
            continue
        verts = [(lon, lat) for lat, lon in boundary]
        poly = ShapelyPolygon(verts)

        # 归一化颜色
        norm_err = (avg_err - vmin) / max(vmax - vmin, 1e-8)
        rgb = plt.cm.YlOrRd(norm_err)

        ax.add_geometries(
            [poly],
            crs=ccrs.PlateCarree(),
            facecolor=rgb,
            edgecolor="black",
            alpha=0.7,
            linewidth=0.6,
        )

    # ---- Colorbar ----
    sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.7)
    cbar.set_label("Average Error (m)", fontsize=12)

    ax.set_title(f"Spatial Error Heatmap (H3 Hex Grid, display res={display_resolution})",
                 fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] 空间误差热力图 (cartopy H3 hex): {save_path}")


# ======================================================================
#  图 7: 训练 vs 验证 Loss 对比
# ======================================================================

def plot_train_val_loss(metrics_data: Dict, save_path: str) -> None:
    """绘制训练 Loss 和验证 Loss 的对比曲线"""
    steps_list = [m["step"] for m in metrics_data.get("training_steps", [])]
    losses = [m["loss"] for m in metrics_data.get("training_steps", [])]
    vsteps = [v["step"] for v in metrics_data.get("validation", [])]
    vloss = [v["loss"] for v in metrics_data.get("validation", [])]

    if not steps_list and not vsteps:
        return

    fig, ax1 = plt.subplots(figsize=(10, 5))

    if steps_list:
        ax1.plot(steps_list, losses, color="#E74C3C", linewidth=1.5, label="Train Loss")
    if vsteps:
        ax1.plot(vsteps, vloss, "o--", color="#C0392B", linewidth=2, markersize=6, label="Val Loss")

    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training vs Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] Train/Val Loss 对比: {save_path}")


# ======================================================================
#  入口: 生成所有图表
# ======================================================================

def generate_all_plots(
    metrics_log_dir: str,
    samples_path: str,
    output_dir: str,
    experiment_name: str = "",
) -> None:
    """
    读取日志和预测数据，生成所有可视化图表。

    参数:
        metrics_log_dir: Printer 保存 metrics JSON 的目录
        samples_path: inference_samples.json 的路径
        output_dir: 可视化 PNG 的输出目录
        experiment_name: 实验名称（用于查找 metrics JSON）
    """
    os.makedirs(output_dir, exist_ok=True)

    # ---- 加载数据 ----
    metrics_data = load_training_metrics(metrics_log_dir, experiment_name)
    sample_details = load_inference_samples(samples_path)
    dataset_path = os.path.join(os.path.dirname(samples_path), "dataset_trajectories.json")
    dataset_trajectories = load_dataset_trajectories(dataset_path)

    has_train_data = metrics_data is not None and len(metrics_data.get("training_steps", [])) > 0
    has_sample_data = sample_details is not None and len(sample_details) > 0
    has_dataset_data = dataset_trajectories is not None and len(dataset_trajectories) > 0

    if not has_train_data and not has_sample_data:
        print("  [ERROR] 无训练指标或预测数据可用于可视化")
        return

    # ---- 图 1: 训练曲线 ----
    if has_train_data:
        plot_training_curves(metrics_data, os.path.join(output_dir, "training_curves.png"))
        plot_train_val_loss(metrics_data, os.path.join(output_dir, "train_val_loss.png"))

    # ---- 图 2-6: 预测相关 ----
    if has_sample_data:
        plot_trajectory_comparison(sample_details, os.path.join(output_dir, "trajectory_comparison.png"))
        plot_h3_grid_trajectory(sample_details, os.path.join(output_dir, "h3_grid_trajectory.png"))
        plot_metrics_summary(sample_details, os.path.join(output_dir, "metrics_summary.png"))
        plot_error_distribution(sample_details, os.path.join(output_dir, "error_distribution.png"))
        plot_spatial_error_heatmap(sample_details, os.path.join(output_dir, "spatial_error_heatmap.png"))

    # ---- 图 7: 原始/模拟完整数据 H3 路径 ----
    if has_dataset_data:
        plot_original_dataset_h3_paths(
            dataset_trajectories,
            os.path.join(output_dir, "original_dataset_h3_paths.png"),
        )

    print(f"\n  所有可视化已保存至: {output_dir}")


# ======================================================================
#  CLI 入口（独立运行）
# ======================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MixTRAJ 可视化生成",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python scripts/run_visualization.py --output-dir outputs/run_42_1778761087\n"
            "  python scripts/run_visualization.py -o outputs/run_42_1778761087 --experiment run_42_1778761087\n"
        ),
    )
    parser.add_argument("--output-dir", "-o", type=str, required=True,
                        help="实验输出目录（包含 logs/ 和 inference_samples.json）")
    parser.add_argument("--experiment", "-e", type=str, default="",
                        help="实验名称（默认自动检测）")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir)
    log_dir = os.path.join(output_dir, "logs")
    samples_path = os.path.join(output_dir, "inference_samples.json")
    viz_dir = os.path.join(output_dir, "visualizations")

    if not os.path.isdir(output_dir):
        print(f"[ERROR] 目录不存在: {output_dir}")
        sys.exit(1)

    # 自动检测实验名称
    exp_name = args.experiment
    if not exp_name:
        # 从 output_dir 的目录名推断
        exp_name = os.path.basename(output_dir)

    print("=" * 60)
    print("  MixTRAJ: 可视化生成")
    print("=" * 60)
    print(f"  输出目录: {output_dir}")
    print(f"  日志目录: {log_dir}")
    print(f"  样本数据: {samples_path}")
    print(f"  实验名称: {exp_name}")
    print()

    generate_all_plots(
        metrics_log_dir=log_dir,
        samples_path=samples_path,
        output_dir=viz_dir,
        experiment_name=exp_name,
    )

    print("\n" + "=" * 60)
    print("  可视化完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
