# 论文与代码对照表

**MixTRAJ: H3-Enhanced Maritime Trajectory Prediction with Mixture of Experts**

---

## 论文核心步骤 → 代码实现

| 论文步骤 | 代码文件 | 功能 |
|---------|---------|------|
| **Step 1** | `scripts/generate_synthetic_data.py` | AIS 数据模拟生成（支持注入异常） |
| **Step 2** | `src/mixtraj/cleaner.py` | DBSCAN 聚类、速度过滤 |
| **Step 3** | `src/mixtraj/h3_tokenizer.py` | 经纬度 → H3 cell → pseudo-octal token |
| **Step 4** | `scripts/tokenizer_pipeline.py` | 序列切分（270 tokens/序列） |
| **Step 5** | `scripts/run_training.py` | MixTRAJ CLM 训练 |
| **Step 6** | `src/mixtraj/generation.py` | 自回归生成 |
| **Step 7** | `src/mixtraj/h3_tokenizer.py` | Token → H3 → 经纬度 |
| **Step 8** | `src/mixtraj/evaluate.py` | Fréchet Distance 评估 |

---

## 模块依赖图

```
scripts/generate_synthetic_data.py
    ↓
scripts/data_cleaner.py
    ↓
scripts/tokenizer_pipeline.py
    ↓
scripts/run_training.py ──→ src/mixtraj/model.py
    ↓                              ↓
scripts/run_visualization.py   src/mixtraj/generation.py
                                   ↓
                              src/mixtraj/evaluate.py
```

---

## 核心模块说明

### `src/mixtraj/` — 核心库

| 文件 | 类/函数 | 用途 |
|------|---------|------|
| `h3_tokenizer.py` | `H3Tokenizer` | H3 编码/解码、pseudo-octal 转换 |
| `model.py` | `MixTRAJConfig`, `MixTRAJLMHead` | MoE + GQA + Sliding Window |
| `cleaner.py` | `DBSCANFilter`, `VelocityFilter` | 数据清洗 |
| `generation.py` | `ConstrainedGenerator` | 约束生成 |
| `evaluate.py` | `frechet_distance`, `multi_sample_evaluation` | 评估指标 |
| `data.py` | `generate_synthetic_trajectories` | 合成数据生成 |
| `train.py` | `train_mixtraj` | 训练器 |

### `scripts/` — 入口脚本

| 文件 | 用途 | 推荐 |
|------|------|------|
| `main_pipeline.py` | 完整流程入口 | |
| `run_training.py` | 训练脚本 | ✅ |
| `run_demo.py` | 快速演示 | ✅ |
| `run_visualization.py` | 可视化 | ✅ |
| `data_cleaner.py` | 数据清洗 | |
| `tokenizer_pipeline.py` | Token化 | |

### 已废弃脚本（请勿使用）

| 废弃文件 | 原因 |
|---------|------|
| `trainer.py` | 功能重复，已统一到 `run_training.py` |
| `predictor.py` | 功能重复，已统一到 `generation.py` |
| `simple_visualize.py` | 功能重复 |
| `visualization.py` | 功能重复 |

---

## 论文配置对照

| 参数 | 论文值 | 代码默认值 |
|------|--------|-----------|
| H3 Resolution | 10 | 10 |
| Sequence Length | 270 | 270 |
| Hidden Size | 256 | 256 |
| MoE Top-K | 2 | 2 |
| Attention Heads | 8 | 8 |
| Context Window | 512 | 512 |

---

## 运行命令

```bash
# 快速演示
python scripts/run_demo.py

# 完整训练
python scripts/run_training.py --config configs/full_training_paper.yaml

# 自定义评估
python scripts/run_visualization.py -o outputs/run_xxx
```
