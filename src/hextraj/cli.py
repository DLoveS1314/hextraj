"""
cli —— 命令行接口模块。

定义了 hextraj 所有子命令（generate-synthetic / preprocess / encode /
train / evaluate / predict）的解析器与入口函数。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .encode import write_corpus
from .evaluate import evaluate_all
from .predict import finest_predicted_cells, predict_track_from_file, write_predictions
from .preprocess import preprocess_file
from .synthetic import SyntheticConfig, write_synthetic_tracks
from .train import train_all_levels
from .visualize import plot_prediction


def _add_common_model_args(parser: argparse.ArgumentParser) -> None:
    """向解析器添加训练/模型共用的命令行参数。"""
    parser.add_argument("--seq-len", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--embedding-dim", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=50)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)


def cmd_generate_synthetic(args: argparse.Namespace) -> None:
    """
    执行 generate-synthetic 子命令。

    从命令行参数构建 SyntheticConfig，生成合成轨迹并写入 CSV。
    """
    cfg = SyntheticConfig(
        n_tracks=args.n_tracks,
        min_points=args.min_points,
        max_points=args.max_points,
        seed=args.seed,
        anomaly_rate=args.anomaly_rate,
        gap_rate=args.gap_rate,
    )
    df = write_synthetic_tracks(args.out, cfg)
    print(f"wrote {len(df)} points to {args.out}")


def cmd_preprocess(args: argparse.Namespace) -> None:
    """执行 preprocess 子命令，读取 CSV 并调用预处理流水线后写出清洗结果。"""
    df = preprocess_file(args.input, args.out, z_threshold=args.z_threshold, max_gap_seconds=args.max_gap_seconds)
    print(f"wrote {len(df)} cleaned points to {args.out}")


def cmd_encode(args: argparse.Namespace) -> None:
    """执行 encode 子命令，对预处理后的轨迹进行多层级 H3 编码并保存语料库。"""
    finest = args.finest_res if args.finest_res == "auto" else int(args.finest_res)
    meta = write_corpus(args.input, args.out, top_res=args.top_res, finest_res=finest)
    print(json.dumps(meta, indent=2))


def cmd_train(args: argparse.Namespace) -> None:
    """执行 train 子命令，遍历语料库中的每个分辨率层级并训练对应的 LSTM 模型。"""
    results = train_all_levels(
        args.corpus,
        args.out,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        device_name=args.device,
    )
    print(json.dumps(results, indent=2))


def cmd_evaluate(args: argparse.Namespace) -> None:
    """执行 evaluate 子命令，加载已训练的模型并计算语料库上的评估指标。"""
    results = evaluate_all(args.corpus, args.models, seq_len=args.seq_len)
    print(json.dumps(results, indent=2))


def cmd_predict(args: argparse.Namespace) -> None:
    """执行 predict 子命令，对指定轨迹进行多层级外推预测并输出结果。"""
    track, predictions = predict_track_from_file(
        args.input,
        args.track_id,
        args.models,
        steps=args.steps,
        observed_points=args.observed_points,
        seq_len=args.seq_len,
        top_k=args.top_k,
    )
    if args.predictions_out:
        write_predictions(predictions, args.predictions_out)
    if args.out:
        plot_prediction(track, finest_predicted_cells(predictions), args.out)
    print(json.dumps(predictions, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    """构建并返回包含所有子命令的顶层参数解析器。"""
    parser = argparse.ArgumentParser(prog="hextraj", description="Hierarchical H3 trajectory prediction")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate-synthetic")
    p.add_argument("--out", required=True)
    p.add_argument("--n-tracks", type=int, default=300)
    p.add_argument("--min-points", type=int, default=120)
    p.add_argument("--max-points", type=int, default=320)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--anomaly-rate", type=float, default=0.01)
    p.add_argument("--gap-rate", type=float, default=0.02)
    p.set_defaults(func=cmd_generate_synthetic)

    p = sub.add_parser("preprocess")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--z-threshold", type=float, default=3.0)
    p.add_argument("--max-gap-seconds", type=int, default=600)
    p.set_defaults(func=cmd_preprocess)

    p = sub.add_parser("encode")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--top-res", type=int, default=5)
    p.add_argument("--finest-res", default="auto")
    p.set_defaults(func=cmd_encode)

    p = sub.add_parser("train")
    p.add_argument("--corpus", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--device", default=None)
    _add_common_model_args(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate")
    p.add_argument("--corpus", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--seq-len", type=int, default=35)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("predict")
    p.add_argument("--input", required=True)
    p.add_argument("--track-id", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--observed-points", type=int, default=30)
    p.add_argument("--seq-len", type=int, default=35)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--out", default=None)
    p.add_argument("--predictions-out", default=None)
    p.set_defaults(func=cmd_predict)
    return parser


def main() -> None:
    """程序主入口：解析参数并派发到对应的子命令处理函数。"""
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()