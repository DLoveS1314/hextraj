"""
配置加载与合并工具

提供：
1. 从 YAML 文件加载完整配置
2. 命令行 `--section.key value` 参数覆盖
3. 合并后返回一个嵌套字典（或 dotdict）
4. 内置默认值，即使不提供配置文件也可运行
"""

from __future__ import annotations

import os
import sys
import json
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 默认配置（与 run_demo.py 原始参数完全一致）
# ---------------------------------------------------------------------------
DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 7,
    "tokenizer": {
        "resolution": 10,
        "vocab_size": 270,
    },
    "model": {
        "name": "mixtraj",
        "hidden_size": 256,
        "n_layers": 4,
        "n_heads": 8,
        "n_kv_heads": 4,
        "n_experts": 4,
        "experts_per_token": 2,
        "sliding_window": 256,
        "max_seq_len": 256,
    },
    "training": {
        "learning_rate": 0.001,
        "optimizer": "adam",
        "weight_decay": 0.0,
        "num_steps": 100,
        "batch_size": 1,
        "save_steps": 10,
        "keep_last_checkpoints": 3,
    },
    "data": {
        "dataset_dir": "data/synthetic",
        "train_path": "data/synthetic/train.json",
        "val_path": "data/synthetic/val.json",
        "test_path": "data/synthetic/test.json",
        "n_trajectories": 50,
        "points_per_trajectory": 150,
        "area_bounds": [48.0, -6.0, 52.0, 2.0],
        "time_interval": 60,
        "train_ratio": 0.8,
        "val_ratio": 0.1,
        "test_ratio": 0.1,
        "context_length": 64,
        "prediction_length": 32,
    },
    "generation": {
        "num_cells": 2,
        "temperature": 1.0,
        "top_k": 50,
        "top_p": 1.0,
    },
    "output": {
        "dir": "outputs",
        "save_model": True,
        "save_metrics": True,
        "save_predictions": True,
        "save_visualizations": False,
    },
}

# 尝试加载 yaml；若不可用则提供降级提示
try:
    import yaml

    _YAML_AVAILABLE = True
except ImportError:  # pragma: no cover
    _YAML_AVAILABLE = False


def _try_load_yaml(path: str) -> Dict[str, Any]:
    """尝试用 yaml 加载文件，失败时尝试用 json 后备。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")

    _, ext = os.path.splitext(path)
    ext = ext.lower()

    # YAML 优先
    if ext in (".yaml", ".yml"):
        if _YAML_AVAILABLE:
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        else:
            raise RuntimeError(
                "PyYAML is required to load .yaml config files. "
                "Install it with: pip install pyyaml"
            )

    # JSON 后备
    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    # 未知扩展名，先试 yaml 再试 json
    if _YAML_AVAILABLE:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    else:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    """
    递归合并两个字典。
    overlay 中的值会覆盖 base 中的值；对 dict 类型会递归合并。
    """
    merged = base.copy()
    for key, value in overlay.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _parse_cli_overrides(args: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    解析 `--section.key value` 形式的命令行参数为嵌套字典。

    示例:
        --model.hidden_size 512 --data.n_trajectories 100
    """
    overrides: Dict[str, Any] = {}
    if args is None:
        args = sys.argv[1:]

    i = 0
    while i < len(args):
        arg = args[i]
        if not arg.startswith("--"):
            i += 1
            continue

        # 去掉前导 --
        key_path = arg[2:]
        if i + 1 >= len(args):
            raise ValueError(f"Missing value for CLI override: {arg}")

        raw_value: str = args[i + 1]
        i += 2

        # 按点号分割成嵌套 key 链
        parts = key_path.split(".")

        # 尝试类型转换
        value: Any = _coerce_value(raw_value)

        # 构建嵌套 dict
        current = overrides
        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]
        current[parts[-1]] = value

    return overrides


def _coerce_value(raw: str) -> Any:
    """将字符串转换为推断的类型。"""
    # 先试特殊字面量
    if raw.lower() in ("true", "yes"):
        return True
    if raw.lower() in ("false", "no"):
        return False
    if raw.lower() == "none":
        return None
    # 试整数
    try:
        return int(raw)
    except ValueError:
        pass
    # 试浮点数
    try:
        return float(raw)
    except ValueError:
        pass
    # 保持字符串
    return raw


def load_config(
    config_path: Optional[str] = None,
    cli_args: Optional[List[str]] = None,
    config_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    加载和合并配置。

    优先级（从低到高）:
        1. 内建默认值
        2. YAML / JSON 配置文件
        3. `--section.key value` 命令行参数

    参数:
        config_path: 配置文件路径（.yaml / .yml / .json）。为 None 则跳过。
        cli_args: 命令行参数（默认从 sys.argv 读取）。
        config_key: 如果配置文件有顶层键，只加载该键下的内容。

    返回:
        完整的合并后配置字典。
    """
    config = DEFAULT_CONFIG.copy()

    # 2. 加载配置文件
    if config_path is not None:
        file_cfg = _try_load_yaml(config_path)
        if config_key is not None and config_key in file_cfg:
            file_cfg = file_cfg[config_key]
        config = _deep_merge(config, file_cfg)

    # 3. 命令行覆盖
    cli_overrides = _parse_cli_overrides(cli_args)
    if cli_overrides:
        config = _deep_merge(config, cli_overrides)

    return config


def config_to_args(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    展平嵌套配置为单层字典（点号分隔 key），
    方便打印或序列化。

    示例:
        {"model": {"hidden_size": 256}} -> {"model.hidden_size": 256}
    """
    flat: Dict[str, Any] = {}

    def _flatten(prefix: str, d: Any) -> None:
        if isinstance(d, dict):
            for k, v in d.items():
                _flatten(f"{prefix}.{k}" if prefix else k, v)
        else:
            flat[prefix] = d

    _flatten("", cfg)
    return flat


def print_config(cfg: Dict[str, Any]) -> None:
    """打印格式化的配置。"""
    flat = config_to_args(cfg)
    max_key_len = max(len(k) for k in flat)
    print("─" * 60)
    print("  Config")
    print("─" * 60)
    for key in sorted(flat):
        print(f"  {key:<{max_key_len}} : {flat[key]}")
    print("─" * 60)
