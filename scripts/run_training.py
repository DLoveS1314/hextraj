#!/usr/bin/env python
"""Config-driven MixTRAJ training pipeline.

The script is intentionally thin: reusable deep-learning components live under
``src/mixtraj`` so datasets, dataloaders, models, trainers, generation and
visualization can be swapped independently.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch

from mixtraj.config import load_config, print_config
from mixtraj.dataloader import build_dataloaders_from_splits
from mixtraj.generation import run_inference
from mixtraj.h3_tokenizer import H3Tokenizer
from mixtraj.models import build_model
from mixtraj.pipeline import (
    build_presplit_datasets,
    create_experiment_paths,
    save_config,
    save_split_dataset_metadata,
    set_seed,
)
from mixtraj.printer import Printer
from mixtraj.train import TrainingRunner
from mixtraj.visual import generate_training_visualizations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MixTRAJ 完整训练流程",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python scripts/run_training.py --config configs/demo_config.yaml\n"
            "  python scripts/run_training.py --dataset_dir data/synthetic/T50_P150_2026-05-18_143052\n"
            "  python scripts/run_training.py --config configs/full_training_paper.yaml --training.num_steps 20\n"
        ),
    )
    parser.add_argument("--config", "-c", type=str, default=None, help="YAML/JSON 配置文件路径")
    parser.add_argument("--seed", type=int, default=None, help="覆盖随机种子")
    parser.add_argument(
        "--dataset_dir", type=str, default=None,
        help="数据集目录路径（自动寻找目录下的 train.json/val.json/test.json）。优先级高于 YAML 配置。"
    )
    parser.add_argument("--resume_checkpoint", type=str, default=None, help="从指定 checkpoint 恢复训练")
    return parser


def backup_resume_source(checkpoint_path: str, output_dir: str) -> None:
    source_model_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    source_exp_dir = os.path.dirname(source_model_dir)
    if not os.path.isdir(source_exp_dir):
        return

    backup_dir = os.path.join(output_dir, "resume_backup", os.path.basename(source_exp_dir))
    os.makedirs(backup_dir, exist_ok=True)
    for name in ("config.yaml", "final_metrics.json", "inference_samples.json"):
        src = os.path.join(source_exp_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(backup_dir, name))
    logs_src = os.path.join(source_exp_dir, "logs")
    logs_dst = os.path.join(backup_dir, "logs")
    if os.path.isdir(logs_src):
        shutil.copytree(logs_src, logs_dst, dirs_exist_ok=True)


def main():
    parser = build_parser()
    parsed, remaining = parser.parse_known_args()

    cfg = load_config(config_path=parsed.config, cli_args=remaining)
    if parsed.resume_checkpoint:
        cfg["resume_checkpoint"] = parsed.resume_checkpoint
    seed = parsed.seed if parsed.seed is not None else int(cfg["seed"])
    set_seed(seed)

    data_cfg = cfg["data"]

    # --dataset_dir 优先级高于 YAML config
    if parsed.dataset_dir:
        dataset_dir = os.path.normpath(parsed.dataset_dir)
        data_cfg["train_path"] = os.path.join(dataset_dir, "train.json")
        data_cfg["val_path"] = os.path.join(dataset_dir, "val.json")
        data_cfg["test_path"] = os.path.join(dataset_dir, "test.json")
        print(f"[dataset_dir override] Using split files from: {dataset_dir}")
    tok_cfg = cfg["tokenizer"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    gen_cfg = cfg["generation"]
    out_cfg = cfg["output"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = create_experiment_paths(out_cfg, seed)
    if parsed.resume_checkpoint:
        backup_resume_source(parsed.resume_checkpoint, paths.output_dir)
    save_config(cfg, paths.output_dir)

    print("=" * 60)
    print("  MixTRAJ: 模块化训练 Pipeline")
    print("=" * 60)
    print_config(cfg)

    print("\n[1] 初始化 tokenizer")
    tokenizer = H3Tokenizer(resolution=int(tok_cfg["resolution"]), vocab_size=int(tok_cfg["vocab_size"]))
    print(f"    词表大小: {tokenizer.get_vocab_size()}")
    print(f"    每个 H3 cell token 数: {tokenizer.cell_token_length}")

    print("\n[2] 加载预切分数据集")
    try:
        train_dataset, val_dataset, test_dataset, split_summaries = build_presplit_datasets(data_cfg, tokenizer)
    except (FileNotFoundError, ValueError) as exc:
        print(f"    [ERROR] {exc}")
        print("    请先运行 scripts/generate_synthetic_splits.py，或手动准备 train/val/test JSON 文件。")
        return None

    metadata_paths = save_split_dataset_metadata(split_summaries, paths.output_dir)
    print(f"    train 轨迹数: {len(split_summaries['train']['token_ids'])}, 样本数: {len(train_dataset)}")
    print(f"    val   轨迹数: {len(split_summaries['val']['token_ids'])}, 样本数: {len(val_dataset)}")
    print(f"    test  轨迹数: {len(split_summaries['test']['token_ids'])}, 样本数: {len(test_dataset)}")
    print(f"    数据集可视化元数据: {metadata_paths['all']}")

    if len(train_dataset) == 0:
        needed = int(data_cfg["context_length"]) + int(data_cfg["prediction_length"])
        print("    [ERROR] 没有可用训练样本。")
        print(f"    每条训练轨迹至少需要 {needed} tokens，请增加点数或降低 context/prediction_length。")
        return None

    print("\n[3] 构建 dataloaders")
    train_loader, val_loader, test_loader, split_sizes = build_dataloaders_from_splits(
        train_dataset,
        val_dataset,
        test_dataset,
        train_cfg,
    )
    print(f"    train/val/test: {split_sizes[0]} / {split_sizes[1]} / {split_sizes[2]}")

    print("\n[4] 构建模型")
    model = build_model(model_cfg, vocab_size=tokenizer.get_vocab_size())
    total_params = model.count_parameters() if hasattr(model, "count_parameters") else sum(p.numel() for p in model.parameters())
    print(f"    model.name: {model_cfg.get('name', 'mixtraj')}")
    print(f"    参数量: {total_params:,}")

    use_compile = bool(train_cfg.get("use_compile", False)) and device.type == "cuda"
    if use_compile:
        compile_mode = train_cfg.get("compile_mode", "default")
        print(f"    torch.compile 开始编译 (mode={compile_mode})，首次运行需等待...")
        model = torch.compile(model, mode=compile_mode)
        print(f"    torch.compile 编译完成")

    printer = Printer(
        log_dir=paths.log_dir,
        experiment_name=paths.experiment_name,
        log_steps=int(train_cfg.get("log_steps", 10)),
        total_steps=int(train_cfg["num_steps"]),
        silent=bool(train_cfg.get("silent_print", True)),
    )
    printer.log_config(cfg)

    merged_train_cfg = dict(train_cfg)
    merged_train_cfg["context_length"] = int(data_cfg["context_length"])
    merged_train_cfg["prediction_length"] = int(data_cfg["prediction_length"])
    merged_train_cfg["output_dir"] = paths.model_dir

    runner = TrainingRunner(
        model=model,
        train_cfg=merged_train_cfg,
        output_dir=paths.model_dir,
        printer=printer,
        device=device,
    )
    if parsed.resume_checkpoint:
        runner.load_checkpoint(parsed.resume_checkpoint)
    trained_model = runner.train(train_loader, val_loader)

    print("\n[6] 推理与评估")
    requested_num_samples = gen_cfg.get("num_samples")
    if requested_num_samples is None:
        inference_num_samples = split_sizes[2]
    else:
        inference_num_samples = min(int(requested_num_samples), split_sizes[2])

    eval_metrics, sample_details = run_inference(
        model=trained_model,
        tokenizer=tokenizer,
        test_loader=test_loader,
        gen_cfg=gen_cfg,
        device=device,
        context_length=int(data_cfg["context_length"]),
        num_samples=inference_num_samples,
    )
    print(f"    评估样本数: {eval_metrics['n_samples']}")
    for key in sorted(k for k in eval_metrics if k != "n_samples"):
        value = eval_metrics[key]
        print(f"    {key}: {value:.2f}" if isinstance(value, float) else f"    {key}: {value}")

    final_metrics = {
        "seed": seed,
        "total_params": int(total_params),
        "vocab_size": tokenizer.get_vocab_size(),
        "model_config": dict(model_cfg),
        "training_config": dict(train_cfg),
        "inference_metrics": eval_metrics,
    }

    metrics_path = os.path.join(paths.output_dir, "final_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(final_metrics, file, indent=2, ensure_ascii=False)
    print(f"\n[7] Metrics: {metrics_path}")

    samples_path = os.path.join(paths.output_dir, "inference_samples.json")
    with open(samples_path, "w", encoding="utf-8") as file:
        json.dump(sample_details, file, indent=2, ensure_ascii=False)
    print(f"    Samples: {samples_path}")

    printer.finish(
        final_metrics={
            "total_params": int(total_params),
            "inference_avg_frechet": eval_metrics.get("avg_frechet_distance", 0),
            "inference_avg_endpoint_error": eval_metrics.get("avg_endpoint_error", 0),
        }
    )

    if bool(out_cfg.get("save_visualizations", True)):
        print("\n[8] 生成可视化")
        try:
            viz_dir = generate_training_visualizations(
                script_dir=os.path.dirname(__file__),
                log_dir=paths.log_dir,
                samples_path=samples_path,
                output_dir=paths.output_dir,
                experiment_name=paths.experiment_name,
            )
            print(f"    可视化已保存: {viz_dir}")
        except Exception as exc:
            print(f"    可视化生成失败: {exc}")
            print(f"    可手动运行: python scripts/run_visualization.py --output-dir {paths.output_dir}")

    print("\n" + "=" * 60)
    print("  Pipeline 完成")
    print(f"  输出目录: {paths.output_dir}")
    print("=" * 60)
    return final_metrics


if __name__ == "__main__":
    main()
