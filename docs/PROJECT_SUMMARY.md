# MixTRAJ 项目概览

**论文**: Enhancing Maritime Trajectory Forecasting via H3 Index and Causal Language Modelling

**状态**: 已完成 | **完成时间**: 2026-05-13

---

## 核心模块

| 模块 | 文件 | 状态 |
|------|------|------|
| H3 Tokenizer | `src/mixtraj/h3_tokenizer.py` | ✅ |
| MixTRAJ 模型 | `src/mixtraj/model.py` | ✅ |
| 数据生成 | `src/mixtraj/data.py` | ✅ |
| 数据清洗 | `src/mixtraj/cleaner.py` | ✅ |
| 约束生成 | `src/mixtraj/generation.py` | ✅ |
| 评估指标 | `src/mixtraj/evaluate.py` | ✅ |
| 训练器 | `src/mixtraj/train.py` | ✅ |
| 可视化 | `src/mixtraj/visual.py` | ✅ |

## 入口脚本

| 脚本 | 用途 |
|------|------|
| `scripts/run_demo.py` | 快速演示 |
| `scripts/run_training.py` | 完整训练 |
| `scripts/run_visualization.py` | 可视化评估 |
| `scripts/main_pipeline.py` | 完整流程 |

## 与论文差异

| 方面 | 论文 | 本实现 |
|------|------|--------|
| 数据 | 法国海军 AIS (170万+) | 模拟合成数据 |
| 模型规模 | hidden=1024, 10层 | hidden=256, 4层 (演示) |

## 核心创新

1. **H3 空间编码** — 六边形网格索引
2. **Pseudo-octal 编码** — 紧凑 token 表示
3. **轨迹即语言** — CLM 框架
4. **Fréchet 评估** — 曲线相似度

## 参考

- [论文代码对照](PAPER_CODE_MAPPING.md)
- [一致性报告](CONSISTENCY_REPORT.md)
- [安装指南](INSTALL.md)
- [变更日志](CHANGELOG.md)
