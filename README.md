# MixTRAJ: H3 海事轨迹预测

基于 H3 网格编码和 Mixture of Experts 的海事轨迹预测模型实现。

---

## 项目结构

```
mixproj/
├── src/mixtraj/           # 核心库
│   ├── h3_tokenizer.py    # H3 编码/解码
│   ├── model.py          # MixTRAJ 模型
│   ├── cleaner.py        # 数据清洗
│   ├── generation.py      # 约束生成
│   ├── evaluate.py       # 评估指标
│   └── ...
├── scripts/              # 入口脚本
│   ├── run_training.py    # 训练 (推荐)
│   ├── run_demo.py       # 快速演示
│   ├── run_visualization.py
│   └── main_pipeline.py  # 完整流程
├── tests/                # 测试
├── configs/              # 配置文件
└── docs/                # 文档
```

## 快速开始

```bash
# 安装依赖
pip install -e .

# 1. 先生成或手动准备 train/val/test split 文件
python scripts/generate_synthetic_splits.py --config configs/demo_config.yaml

# 2. 训练只读取 split 文件，不再在训练流程中生成数据
python scripts/run_training.py --config configs/demo_config.yaml

# 3. 快速演示同样读取 split 文件
python scripts/run_demo.py --config configs/demo_config.yaml
```

## 核心步骤

| Step | 功能 | 文件 |
|------|------|------|
| 1 | 前置数据生成/手动切分 | `scripts/generate_synthetic_splits.py` 或自备 `train.json` / `val.json` / `test.json` |
| 2 | 模型训练 | `scripts/run_training.py` |
| 3 | 测试集推理与评估 | `scripts/run_training.py` 训练结束后自动读取 test split |
| 4 | Web 测试集实时推理 | `webapp/backend/model_manager.py` 读取实验输出中的 `test_trajectories.json` |
| 5 | 可视化 | `scripts/run_visualization.py` |

## 深入文档

- [论文代码对照](docs/PAPER_CODE_MAPPING.md)
- [一致性报告](docs/CONSISTENCY_REPORT.md)
- [安装指南](docs/INSTALL.md)
- [变更日志](docs/CHANGELOG.md)

## 依赖

- Python 3.10+
- PyTorch 2.0+
- h3-py
- transformers
