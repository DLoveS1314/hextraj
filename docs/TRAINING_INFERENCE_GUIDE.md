# MixTRAJ 训练与推理流程详解

本文档基于 [src/mixtraj/](../../src/mixtraj/) 和 [scripts/run_training.py](../../scripts/run_training.py) 的源码，全面梳理 MixTRAJ 的训练、测试全流程以及输入输出数据格式。

---

## 一、整体流程概览

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                            MixTRAJ 完整 Pipeline                             │
│                                                                              │
│  [1]原始轨迹    [2]H3 Token化    [3]数据集构建    [4]模型构建    [5]训练     │
│  ┌─────────┐   ┌───────────┐   ┌───────────┐   ┌─────────┐   ┌─────────┐   │
│  │lat/lon  │──▶│16-token   │──▶│Trajectory │──▶│MixTRAJ  │──▶│CLM Loss │   │
│  │坐标序列  │   │序列/cell  │   │TokenDataset│  │+ MoE    │   │反向传播  │   │
│  └─────────┘   └───────────┘   └───────────┘   └─────────┘   └─────────┘   │
│                                                                              │
│                                                [6]推理 & 评估               │
│                                                ┌─────────────────┐          │
│                                                │constrained_generate         │
│                                                │→ 预测坐标 → 评估指标        │
│                                                └─────────────────┘          │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 二、各阶段详细说明

### 阶段 1：数据准备（生成 → 清洗 → 切分）

**入口脚本**: [scripts/generate_synthetic_splits.py](../../scripts/generate_synthetic_splits.py)

该脚本独立于训练流程运行，一步完成"生成原始轨迹 → 清洗 → 切分 train/val/test"全过程，不再需要手动依次运行多个脚本。

```
用法:
  python scripts/generate_synthetic_splits.py --config configs/demo_config.yaml
  python scripts/generate_synthetic_splits.py --config configs/full_training_paper.yaml
```

#### 1.1 原始轨迹生成

**核心类**: [src/mixtraj/data.py](../../src/mixtraj/data.py) → `SyntheticTrajectoryGenerator`

每条轨迹由随机起点 + 随机航向/速度，用简化的运动模型生成点序列。配置参数：

```yaml
data:
  n_trajectories: 50          # 生成轨迹条数
  points_per_trajectory: 150  # 每条轨迹点数
  area_bounds: [48.0, -6.0, 52.0, 2.0]  # 地理范围 (英吉利海峡)
  time_interval: 60           # 时间间隔（秒）
  speed_min: 5.0              # 最小速度（节）
  speed_max: 25.0             # 最大速度（节）
```

每条原始轨迹的数据结构：

```json
{
    "mmsi": "492817364",
    "vessel_type": "cargo",
    "points": [
        {"timestamp": 1712345678, "lat": 50.97, "lon": -0.10, "sog": 12.3, "cog": 45.0},
        {"timestamp": 1712345738, "lat": 50.98, "lon": -0.09, "sog": 13.1, "cog": 47.2},
        ...
    ]
}
```

#### 1.2 异常注入

生成后对原始轨迹随机注入 4 类 AIS 异常（模拟真实数据中的噪声）：

| 异常类型 | 默认概率 | 表现 |
|----------|:---:|------|
| Teleportation（GPS 跳变） | 5% | 某点经纬度瞬间跳变 0.5°~1° |
| Erratic Jumps（异常抖动） | 10% | 连续 3~5 个点小幅随机抖动 |
| Duplicate Timestamps（重复时间戳） | 8% | 同一时间戳出现两个位置接近的点 |
| Zero Speed（零速） | 15% | 2~5 个点的 SOG 被置为 0 |

#### 1.3 6 步清洗流程

**核心代码**: [src/mixtraj/cleaner.py](../../src/mixtraj/cleaner.py) → `clean_single_trajectory()`

| 步骤 | 方法 | 作用 |
|:---:|------|------|
| 1 | Level-1 DBSCAN (eps=10°) | 过滤全局离群点 |
| 2 | 时间戳去重 | 移除 1 秒内重复的点 |
| 3 | SOG=0 移除 | 移除静止记录 |
| 4 | Level-2 DBSCAN (eps=0.1°) + 小簇过滤 | 过滤局部抖动簇 |
| 5~6 | 速度过滤 (>100 km/h) | 移除不合理高速点 |

> 清洗后轨迹点数不足 5 个的整条丢弃。

#### 1.4 轨迹级切分

清洗后的轨迹按比例**按轨迹级别**随机切分（非点级别，避免数据泄露）：

```
train : val : test = 0.8 : 0.1 : 0.1
```

#### 1.5 输出文件清单

运行后在 `data/<dataset_dir>/` 下生成以下文件：

| 文件名 | 内容 | 格式 |
|--------|------|------|
| `raw_trajectories.json` | 全部原始轨迹（含异常注入），附带生成配置 | `{trajectories: [...], config: {...}}` |
| `cleaning_stats.json` | 清洗统计（汇总 + 每条轨迹的 6 步独立统计） | `{summary: {...}, per_trajectory: [...]}` |
| `split_stats.json` | 切分统计（seed、比例、各集大小） | `{seed, ratios, sizes}` |
| `latest_run.txt` | 最近一次运行的输出目录路径 | 单行文本 |
| `train.json` | 训练集：`[{coords: [...], h3_cells: [...]}, ...]` | 轨迹坐标 + H3 cell（供训练加载） |
| `val.json` | 验证集（同上格式） | |
| `test.json` | 测试集（同上格式） | |

**train/val/test 每条记录的数据结构**：

```json
{
    "mmsi": "406088356",
    "vessel_type": "cargo",
    "coords": [[50.97, -0.10], [50.98, -0.09], ...],
    "h3_cells": ["8a194a0a0417fff", "8a194a0a0427fff", ...]
}
```

这是后续 [阶段 2](#阶段-2h3-坐标--token-编码) 中 `tokenize_trajectories()` 的直接输入。

#### 1.6 数据集注册与训练使用

每次运行 `generate_synthetic_splits.py` 都会自动注册到 `data/datalist.json`：

```json
[
    {
        "name": "T50_P150_2026-05-18_143052",
        "path": "E:/.../data/synthetic/T50_P150_2026-05-18_143052",
        "n_trajectories": 50,
        "points_per_trajectory": 150,
        "created_at": "2026-05-18 14:30:52"
    }
]
```

**训练时选择数据集有两种方式：**

1. **手动修改 YAML 配置**：
```yaml
data:
  train_path: data/synthetic/T50_P150_2026-05-18_143052/train.json
  val_path:   data/synthetic/T50_P150_2026-05-18_143052/val.json
  test_path:  data/synthetic/T50_P150_2026-05-18_143052/test.json
```

2. **使用 CLI `--dataset_dir` 参数**（优先级高于 YAML）：
```bash
python scripts/run_training.py --config configs/demo_config.yaml \
    --dataset_dir data/synthetic/T50_P150_2026-05-18_143052
```

Web 前端启动训练时，可通过下拉框从 `datalist.json` 中直接选取数据集。

---

### 阶段 2：H3 坐标 → Token 编码

**核心代码**: [src/mixtraj/h3_tokenizer.py](../../src/mixtraj/h3_tokenizer.py) → `H3Tokenizer`

#### 编码流程

```
(lat, lon) 坐标
    │
    ▼  h3.latlng_to_cell(lat, lon, resolution=10)
H3 Cell ID 字符串（如 "8a194a0a0417fff"）
    │
    ▼  h3_to_pseudo_octal()
17 位伪八进制字符串（如 "0c141020435077777"）
    │
    ▼  拆分为 16 个 fragments
[B:0c, L01:1, L02:4, L03:1, L04:0, L05:2, L06:0, L07:4, L08:3, L09:5, L10:0, L11:7, L12:7, L13:7, L14:7, L15:7]
    │
    ▼  tokens_to_ids()
16 个 token ID，如 [2, 130, 138, 130, 128, 136, 128, 132, 139, 133, 128, 135, 135, 135, 135, 135]
```

#### 关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `resolution` | 10 | H3 分辨率（六边形边长约 65m） |
| `vocab_size` | 270 | 词汇表大小 |
| `cell_token_length` | 16 | 每个 H3 格子用 16 个 token 表示 |

#### 词汇表结构（270 个 token）

| 类型 | 数量 | 示例 | 说明 |
|------|------|------|------|
| 基础单元 token | 122 | `B:00` ~ `B:7a` | H3 分辨率 0 的基础格子 |
| 层级数字 token | 120 | `L01:0` ~ `L15:7` | 15 层 × 8 个数字（0-7） |
| 特殊标记 token | 28 | `<pad>`, `<bos>`, `<eos>`, `<unk>`, `<mask>`, `<sep>`, \(\langle\)reserved_00\(\rangle\)~\(\langle\)reserved_21\(\rangle\) | 序列控制标记 |

#### 数据变换示例

```
输入: 1 个 (lat, lon) 坐标点 → 输出: 16 个 token ID
输入: 1 条 100 个点的轨迹  → 输出: 100 × 16 = 1600 个 token ID
```

---

### 阶段 3：数据集构建

**核心代码**: [src/mixtraj/datasets.py](../../src/mixtraj/datasets.py) → `TrajectoryTokenDataset`

#### 两套预设配置

项目的两个 YAML 配置文件各自定义了不同的 context/prediction 长度，均直接从对应的 YAML 文件中读取：

| 配置 | 文件 | `context_length` | `prediction_length` | 即 context cells | 即 pred cells |
|------|------|-------------------|----------------------|:---:|:---:|
| **Demo** | [demo_config.yaml](../../configs/demo_config.yaml) L52-L53 | **64** | **32** | 4 | 2 |
| **论文级** | [full_training_paper.yaml](../../configs/full_training_paper.yaml) L31-L32 | **960** | **1440** | 60 | 90 |

> 换算：`cell_token_length = 16`，所以 `context_cells = context_length ÷ 16`。

---

#### 以 Demo 配置为例的样本构造方式（滑动窗口）

```
原始轨迹 (token化后): [T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, ..., T1600]
                       │      context=64 tokens      │  prediction=32 tokens │
                       
样本1: T1 ~ T96
样本2: T17 ~ T112   ← 以 cell_token_length=16 为步长滑动
样本3: T33 ~ T128
...
```

#### 每个 Dataset 样本的数据结构

> Demo 配置每条样本共 96 token；论文级配置同理，每条共 `960 + 1440 = 2400` token。

```python
{
    "input_ids":             torch.Tensor([...]),  # shape: (context+pred,)
    "source_trajectory_idx": torch.Tensor(0),      # 来源轨迹编号
    "start_token_idx":       torch.Tensor(0)       # 在原始轨迹中的起始 token 位置
}
```

**重要**：这是一个 CLM（因果语言模型）任务。`input_ids` 的前 `context_length` 个 token 是上下文，但全部 token（context+pred）都参与 loss 计算（通过 shift-predict 方式）。

#### DataLoader 的 batch 输出

由 `collate_token_batch()` 函数组装：

```python
{
    "input_ids":             torch.Tensor([[...], [...]])  # shape: (batch_size, context+pred)
    "source_trajectory_idx": torch.Tensor([0, 1])          # shape: (batch_size,)
    "start_token_idx":       torch.Tensor([0, 16])         # shape: (batch_size,)
}
```

---

### 阶段 4：模型架构

**核心代码**: [src/mixtraj/model.py](../../src/mixtraj/model.py) → `MixTRAJ`

#### 模型结构

```
input_ids (batch_size, seq_len)
    │
    ▼  Embedding
(batch_size, seq_len, hidden_size)
    │
    ▼  N × TransformerBlock
    │  ├── Pre-Norm Attention (Grouped Query Attention)
    │  │   ├── Q: 16 heads
    │  │   ├── K,V: 8 heads (重复为 16)
    │  │   └── Causal + Sliding Window (256) mask
    │  └── Pre-Norm MoE (Mixture of Experts)
    │      ├── 8 个 Expert MLP (hidden→4×hidden→hidden)
    │      └── Top-2 Gating
    │
    ▼  LayerNorm → lm_head
logits (batch_size, seq_len, vocab_size)
```

#### 论文版 vs Demo 版参数对比

| 参数 | 论文版本 | Demo 默认值 | 说明 |
|------|---------|------------|------|
| `hidden_size` | 1024 | 256 | 隐藏层维度 |
| `n_layers` | 10 | 4 | Transformer 层数 |
| `n_heads` | 16 | 8 | 注意力头数 |
| `n_kv_heads` | 8 | 4 | KV 头数 (GQA) |
| `n_experts` | 8 | 4 | MoE 专家数 |
| `experts_per_token` | 2 | 2 | 每 token 激活专家数 |
| `sliding_window` | 256 | 256 | 滑动窗口大小 |
| `max_seq_len` | 2560 | 256 | 最大序列长度 |

#### 模型前向传播输入输出

```python
# 输入
model(input_ids: torch.Tensor)  # shape: (batch_size, seq_len)
    │
    ▼
# 输出
{
    "loss":   torch.Tensor,     # scalar，CrossEntropy loss（shift-predict）
    "logits": torch.Tensor      # shape: (batch_size, seq_len, 270)
}
```

#### CLM Loss 计算方式

采用的是标准的 CLM shift-predict 方式：

```
输入:  [T1, T2, T3, ..., Tn]            ← n = context_length + prediction_length
logits: [L1, L2, L3, ..., Ln]
        ↓    ↓    ↓         ↓
预测:  [T2, T3, T4, ..., ??]

loss = CrossEntropy(
    logits[:, :-1, :].reshape(-1, 270),   # 前 n-1 个位置的预测 (shift)
    input_ids[:, 1:].reshape(-1)           # 后 n-1 个位置的真实标签
)
```

即 **logits 位置 i 预测的是 input_ids 位置 i+1**。

`<pad>` token (ID=0) 在 loss 中被忽略。

---

### 阶段 5：训练循环

**核心代码**: [src/mixtraj/train.py](../../src/mixtraj/train.py) → `TrainingRunner`

#### 训练参数

```yaml
training:
  learning_rate: 0.001
  optimizer: adam          # adam / adamw / sgd
  weight_decay: 0.0
  num_steps: 100           # 总优化步数
  batch_size: 1            # 每步样本数
  gradient_accumulation_steps: 1
  max_grad_norm: 1.0
  warmup_steps: 0
  scheduler: cosine        # cosine / linear
  log_steps: 10            # 每 N 步打印日志
  eval_steps: 50           # 每 N 步做验证
  save_steps: 200          # 每 N 步保存 checkpoint
```

#### 训练流程

```
for step = 1 to num_steps:
    │
    ├── 从 train_loader 取一个 batch
    │   {input_ids: (batch, seq_len), source_trajectory_idx, start_token_idx}
    │
    ├── model(input_ids) → {loss, logits}
    │   loss = CrossEntropy(shifted_logits, shifted_labels)
    │
    ├── loss.backward()
    ├── clip_grad_norm_(max_grad_norm=1.0)
    ├── optimizer.step()
    │
    ├── 更新学习率 (warmup + cosine/linear scheduler)
    │
    ├── 每 log_steps 步：打印 StepMetrics
    │   {step, loss, learning_rate, grad_norm, tokens_per_second}
    │
    ├── 每 eval_steps 步：验证
    │   model.eval() → 计算 val_loss, perplexity
    │   → 记录 ValidationMetrics
    │   → 若 val_loss 更优则保存 best_model.pt
    │
    └── 每 save_steps 步：保存 checkpoint_step_N.pt
```

#### 训练日志输出

训练过程中保存在 `outputs/<experiment>/logs/metrics_<exp>.json` 中：

```json
{
    "experiment_name": "run_7_1778763611",
    "total_steps": 20,
    "training_steps": [
        {"step": 1,  "loss": 5.825, "learning_rate": 0.000994, "grad_norm": 2.317, "tokens_per_second": 869},
        {"step": 2,  "loss": 5.239, "learning_rate": 0.000978, "grad_norm": 2.609, "tokens_per_second": 19199},
        ...
    ],
    "validation": [
        {"step": 10, "loss": 3.317, "perplexity": 27.59},
        {"step": 20, "loss": 2.950, "perplexity": 19.11}
    ],
    "final_metrics": {
        "total_params": 696836,
        "inference_avg_frechet": 693093.5,
        "inference_avg_endpoint_error": 553617.0
    }
}
```

#### 模型 Checkpoint 输出

保存在 `outputs/<experiment>/models/` 中：

```python
{
    "model_state_dict":    {...},    # 模型权重
    "optimizer_state_dict": {...},   # 优化器状态
    "global_step":         20,       # 当前步数
    "config":              {...},    # 训练配置
    "val_loss":            2.95,     # (仅 best_model)
    "val_perplexity":      19.11     # (仅 best_model)
}
```

---

### 阶段 6：推理（Inference）与评估

**核心代码**: [src/mixtraj/generation.py](../../src/mixtraj/generation.py) → `constrained_generate()` 和 `run_inference()`

#### 6.1 推理过程

```
输入: context_coords (例如 3 个 (lat,lon) 坐标点)
    │
    ▼  tokenizer.encode_trajectory()
3 × 16 = 48 个 token ID
    │
    ▼  constrained_generate(model, tokenizer, input_ids, num_cells=N)
逐个 token 生成，共 N × 16 步
    │
    ▼  tokenizer.decode_token_sequence()
预测坐标 [(lat1, lon1), (lat2, lon2), ...]
```

#### 约束生成（Constrained Decoding）

在生成每个 token 时，根据当前在 cell 内的位置限制候选 token：

```
位置 0：只能选 B:00 ~ B:7a (基础单元 token)
位置 1-10：只能选 L01:0 ~ L10:6 (前 10 层的有效数字)
位置 11-15：只能选 L11:7 ~ L15:7 (超出 resolution 的层级，固定为 7)
```

#### 6.2 评估指标

**核心代码**: [src/mixtraj/evaluate.py](../../src/mixtraj/evaluate.py)

| 指标 | 说明 | 计算方式 |
|------|------|----------|
| **Fréchet distance** | 轨迹曲线相似度 | 离散 Fréchet 距离（Haversine） |
| **Endpoint error** | 终点误差 | 预测终点与真实终点的 Haversine 距离 |
| **Mean distance** | 平均点对距离 | 对应点之间 Haversine 距离的均值 |
| **Median distance** | 中位点对距离 | 对应点之间 Haversine 距离的中位数 |
| **Perplexity** | 语言模型困惑度 | exp(val_loss) |

#### 6.3 推理输出（inference_samples.json）

保存在 `outputs/<experiment>/inference_samples.json`：

```json
[
    {
        "sample_id": 0,
        "context_coords": [              // ★ 输入的上下文轨迹
            [50.975, -0.105],
            [50.976, -0.103],
            [50.976, -0.100]
        ],
        "predicted_coords": [            // ★ 模型预测的轨迹
            [44.120, -4.093],
            [51.989, -2.600]
        ],
        "ground_truth_coords": [         // ★ 真实轨迹（用于对比）
            [50.977, -0.097],
            [50.981, -0.091]
        ],
        "context_h3_cells": [            // 上下文对应的 H3 cell
            "8a194a0a0417fff",
            "8a194a0a0427fff",
            "8a194a0a0577fff"
        ],
        "predicted_h3_cells": [          // 预测的 H3 cell
            "8a184a406b9ffff",
            "8a1958c634d7fff"
        ],
        "ground_truth_h3_cells": [       // 真实的 H3 cell
            "8a194a0a0ccffff",
            "8a194a0a0d47fff"
        ],
        "metrics": {
            "frechet_distance_m": 819014.6,
            "endpoint_error_m": 206765.0,
            "mean_distance_m": 512889.8,
            "median_distance_m": 512889.8
        }
    },
    ...  // 更多样本
]
```

---

## 三、完整数据变换链

```
┌───────────────────────────────────────────────────────────────────────┐
│                          数据变换全景图                                │
├─────────────┬─────────────────┬─────────────────┬─────────────────────┤
│   阶段      │   输入格式       │   输出格式       │   关键参数           │
├─────────────┼─────────────────┼─────────────────┼─────────────────────┤
│ 数据生成    │  (无/配置)       │ [(lat,lon),...] │ area_bounds,         │
│             │                 │ × N条轨迹       │ n_trajectories       │
├─────────────┼─────────────────┼─────────────────┼─────────────────────┤
│ H3 编码     │ [(lat,lon),...] │ [token_id,...]  │ resolution=10        │
│             │ 100 点/轨迹     │ 1600 token/轨迹 │ cell_token_length=16 │
├─────────────┼─────────────────┼─────────────────┼─────────────────────┤
│ 数据集构建  │ [token_id,...]  │ {input_ids:      │ context_length (=4或60 cells)  │
│             │ 长序列          │  (context+pred,) │ prediction_length (=2或90 cells)│
│             │                 │ × M 个样本      │ stride = cell_token_length(16)  │
├─────────────┼─────────────────┼─────────────────┼─────────────────────┤
│ 模型训练    │ input_ids       │ {loss, logits}  │ hidden_size,         │
│             │ (batch, 96)     │                 │ n_layers, n_heads... │
├─────────────┼─────────────────┼─────────────────┼─────────────────────┤
│ 推理        │ context_coords  │ predicted_coords│ num_cells=2          │
│             │ [(lat,lon),...] │ [(lat,lon),...] │ temperature=1.0      │
├─────────────┼─────────────────┼─────────────────┼─────────────────────┤
│ 评估        │ predicted vs    │ fréchet,        │ Haversine 距离       │
│             │ ground_truth    │ endpoint_error..│                      │
└─────────────┴─────────────────┴─────────────────┴─────────────────────┘
```

---

## 四、关键文件索引

| 文件 | 功能 |
|------|------|
| [src/mixtraj/data.py](../../src/mixtraj/data.py) | 合成轨迹生成器 |
| [src/mixtraj/h3_tokenizer.py](../../src/mixtraj/h3_tokenizer.py) | H3 编码/解码、pseudo-octal 映射 |
| [src/mixtraj/datasets.py](../../src/mixtraj/datasets.py) | TrajectoryTokenDataset、tokenize |
| [src/mixtraj/dataloader.py](../../src/mixtraj/dataloader.py) | DataLoader 构建、collate |
| [src/mixtraj/model.py](../../src/mixtraj/model.py) | MixTRAJ 模型（MoE + Attention） |
| [src/mixtraj/models.py](../../src/mixtraj/models.py) | 模型工厂注册 |
| [src/mixtraj/train.py](../../src/mixtraj/train.py) | TrainingRunner 训练循环 |
| [src/mixtraj/generation.py](../../src/mixtraj/generation.py) | constrained_generate 推理 |
| [src/mixtraj/evaluate.py](../../src/mixtraj/evaluate.py) | Fréchet distance 评估 |
| [src/mixtraj/config.py](../../src/mixtraj/config.py) | 配置加载与管理 |
| [src/mixtraj/pipeline.py](../../src/mixtraj/pipeline.py) | 数据集构建、实验路径等 |
| [scripts/run_training.py](../../scripts/run_training.py) | 训练入口脚本 |
| [configs/demo_config.yaml](../../configs/demo_config.yaml) | 示例配置文件 |
