# 论文 - 代码对照文档

**日期**: 2026-05-14  
**论文**: Enhancing Maritime Trajectory Forecasting via H3 Index and Causal Language Modeling  

---

## 目录

1. [数据预处理 (Step 1)](#step-1-数据预处理)
2. [H3 Tokenization (Step 2-4)](#step-2-4-h3-tokenization)
3. [模型架构 (Step 5-6)](#step-5-6-模型架构)
4. [预测与还原 (Step 6-7)](#step-6-7-预测与还原)
5. [评估 (Step 8)](#step-8-评估)
6. [文件结构](#文件结构)

---

## Step 1: 数据预处理

### 论文描述

> **Step 1**: AIS data cleaning
> 1. Level-1 DBSCAN (epsilon=10) - 移除全局离群点
> 2. 按 MMSI 分组并排序
> 3. 移除重复时间戳的记录
> 4. 移除 SOG (Speed Over Ground) = 0 的记录
> 5. Level-2 DBSCAN (epsilon=0.1) - 移除抖动
> 6. 移除 centroid 距离 < 15m 的 clusters
> 7. 相邻点推算速度 > 100 km/h 的视为 teleportation 并移除

### 代码实现

| 功能 | 文件 | 位置 | 状态 |
|------|------|------|------|
| 模拟数据生成 (含异常注入) | `scripts/generate_synthetic_data.py` | `SyntheticAISGenerator` | ✅ 完成 |
| Teleportation 异常注入 | `scripts/generate_synthetic_data.py` | `inject_teleportation()` | ✅ 完成 |
| Erratic Jumps 异常注入 | `scripts/generate_synthetic_data.py` | `inject_erratic_jumps()` | ✅ 完成 |
| 重复时间戳异常注入 | `scripts/generate_synthetic_data.py` | `inject_duplicates()` | ✅ 完成 |
| 零速度异常注入 | `scripts/generate_synthetic_data.py` | `inject_zero_speed()` | ✅ 完成 |
| Level-1 DBSCAN | `src/mixtraj/cleaner.py` | `dbscan_clustering()` | ✅ 完成 |
| 移除重复时间戳 | `src/mixtraj/cleaner.py` | `remove_duplicates()` | ✅ 完成 |
| 移除零速度记录 | `src/mixtraj/cleaner.py` | `remove_zero_speed_points()` | ✅ 完成 |
| Level-2 DBSCAN + 小簇移除 | `src/mixtraj/cleaner.py` | `filter_small_clusters()` | ✅ 完成 |
| 速度阈值过滤 | `src/mixtraj/cleaner.py` | `filter_by_speed()` | ✅ 完成 |
| 完整清洗流程 | `scripts/data_cleaner.py` | `AISTrajectoryCleaner` | ✅ 完成 |

### 数据格式

**原始数据** (`data/raw/raw_trajectories.json`):
```json
{
  "metadata": { ... },
  "anomaly_stats": {
    "teleportation": 123,
    "erratic_jumps": 45,
    ...
  },
  "trajectories": [
    {
      "mmsi": "123456789",
      "vessel_type": "cargo",
      "points": [
        {
          "timestamp": 1691443200,
          "lat": 50.5,
          "lon": 0.5,
          "sog": 15.2,
          "cog": 90.0,
          "anomaly_type": null
        },
        ...
      ]
    }
  ]
}
```

**清洗后数据** (`data/cleaned/cleaned_trajectories.json`):
```json
{
  "metadata": { ... },
  "cleaning_stats": {
    "removed_by_level1_dbscan": 50,
    "removed_duplicates": 100,
    ...
  },
  "trajectories": [ ... ]
}
```

---

## Step 2-4: H3 Tokenization

### 论文描述

> **Step 2**: Latitude/Longitude -> H3 cell (resolution 10)
>
> **Step 3**: H3 cell -> pseudo-octal token
> - 丢弃前 12 bits
> - Base cell: 编码为 2 字符 hex
> - 每个 resolution level: 编码为 1 位 octal (0-6)
> - 映射到 270-token 词表
>
> **Step 4**: 序列切分 (sliding window, max 2560 tokens)

### 代码实现

| 功能 | 文件 | 位置 | 状态 |
|------|------|------|------|
| 经纬度 -> H3 cell (res=10) | `src/mixtraj/h3_tokenizer.py` | `latlng_to_h3()` | ✅ 完成 |
| H3 cell -> pseudo-octal | `src/mixtraj/h3_tokenizer.py` | `h3_to_pseudo_octal()` | ✅ 完成 |
| 固定 270-token 映射表 | `src/mixtraj/h3_tokenizer.py` | `create_pseudo_octal_mapping()` | ✅ 完成 |
| 完整 encode (latlng -> token) | `src/mixtraj/h3_tokenizer.py` | `H3Tokenizer.encode()` | ✅ 完成 |
| 序列切分 | `src/mixtraj/h3_tokenizer.py` | `chunk_sequence()` | ✅ 完成 |
| Tokenization 流程 | `scripts/tokenizer_pipeline.py` | `TokenizationPipeline` | ✅ 完成 |

### 实现细节

**H3 Tokenizer 核心类**:
```python
class H3Tokenizer:
    def __init__(self, resolution=10, vocab_size=270):
        self.vocab_size = 270  # 论文词表大小
        self.pseudo_octal_to_token = create_pseudo_octal_mapping()
        self.token_to_pseudo_octal = {v: k for k, v in self.pseudo_octal_to_token.items()}
```

**Pseudo-octal 格式**:
```
B{base_cell:02d}R{res0}R{res1}...
示例: B12R3R5
```

---

## Step 5-6: 模型架构

### 论文描述

> **Model Architecture**:
> - Vocabulary size: 270
> - Hidden size: 1024
> - Number of layers: 10
> - Number of attention heads: 16
> - Number of KV heads (GQA): 8
> - Number of experts (MoE): 8
> - Experts per token: 2 (top-2 routing)
> - Sliding window: 256 tokens
> - Max sequence length: 2560
> - Intermediate size: 4096 (hidden_size * 4)

### 代码实现

| 功能 | 文件 | 位置 | 状态 |
|------|------|------|------|
| MoE Layer (8 experts) | `src/mixtraj/model.py` | `MoELayer` | ✅ 完成 |
| Top-2 routing | `src/mixtraj/model.py` | `MoELayer.forward()` | ✅ 完成 |
| Grouped Query Attention (GQA) | `src/mixtraj/model.py` | `Attention` | ✅ 完成 |
| Sliding Window Attention | `src/mixtraj/model.py` | `Attention.forward()` | ✅ 完成 |
| Transformer Block | `src/mixtraj/model.py` | `TransformerBlock` | ✅ 完成 |
| MixTRAJ 主模型 | `src/mixtraj/model.py` | `MixTRAJ` | ✅ 完成 |
| 训练流程 | `scripts/trainer.py` | `Trainer` | ✅ 完成 |

### 模型参数对照

| 参数 | 论文值 | 代码值 |
|------|--------|--------|
| vocab_size | 270 | 270 |
| hidden_size | 1024 | 1024 |
| n_layers | 10 | 10 |
| n_heads | 16 | 16 |
| n_kv_heads | 8 | 8 |
| n_experts | 8 | 8 |
| experts_per_token | 2 | 2 |
| sliding_window | 256 | 256 |
| max_seq_len | 2560 | 2560 |

### 模型参数量

| 组件 | 参数量 |
|------|--------|
| Embedding | ~ 0.27 M |
| Attention Projections | ~ 20 M |
| MoE Experts (8 * 4*hidden_size) | ~ 134 M |
| Layer Norms + LM Head | ~ 2 M |
| **总计** | **~ 156 M** |

---

## Step 6-7: 预测与还原

### 论文描述

> **Step 6**: Autoregressive generation (CLM)
> - Context: up to 60 minutes (1s interval = 3600 tokens, 但实际模型用 sliding window)
> - Prediction: 90 minutes
> - Sampling: Temperature + top-k
>
> **Step 7**: Token -> Latitude/Longitude
> 1. 270 token -> pseudo-octal (反向映射)
> 2. pseudo-octal -> H3 cell (解码)
> 3. H3 cell -> centroid (h3_to_geo)

### 代码实现

| 功能 | 文件 | 位置 | 状态 |
|------|------|------|------|
| 自回归生成 | `src/mixtraj/model.py` | `MixTRAJ.generate()` | ✅ 完成 |
| Token -> pseudo-octal | `src/mixtraj/h3_tokenizer.py` | `token_to_pseudo_octal` | ✅ 完成 |
| Pseudo-octal -> H3 cell | `src/mixtraj/h3_tokenizer.py` | `pseudo_octal_to_h3()` | ✅ 完成 |
| H3 cell -> lat/lon | `src/mixtraj/h3_tokenizer.py` | `h3_to_latlng()` | ✅ 完成 |
| 完整 decode (token -> lat/lng) | `src/mixtraj/h3_tokenizer.py` | `H3Tokenizer.decode()` | ✅ 完成 |
| 预测流程 | `scripts/predictor.py` | `Predictor` | ✅ 完成 |

### 解码流程

```python
# token -> pseudo-octal -> H3 -> lat/lng
def decode(token_id):
    pseudo_octal = token_to_pseudo_octal[token_id]
    h3_cell = pseudo_octal_to_h3(pseudo_octal)
    lat, lng = h3.cell_to_latlng(h3_cell)
    return lat, lng
```

---

## Step 8: 评估

### 论文描述

> **Step 8**: Evaluation
> - **Frechet Distance** - 主要指标 (轨迹形状相似度)
> - **Haversine Distance** - 辅助指标 (点对点距离)
> - **Endpoint Error** - 终点误差
> - **Relative Deviation** - 相对偏差
>
> 基准模型对比:
> - GRU
> - Transformer
> - LSTM

### 代码实现

| 功能 | 文件 | 位置 | 状态 |
|------|------|------|------|
| Haversine Distance | `src/mixtraj/evaluate.py` | `haversine_distance()` | ✅ 完成 |
| Frechet Distance | `src/mixtraj/evaluate.py` | `frechet_distance()` | ✅ 完成 |
| 完整评估 | `src/mixtraj/evaluate.py` | `evaluate_trajectory_prediction()` | ✅ 完成 |
| 评估流程 | `scripts/predictor.py` | `main()` | ✅ 完成 |

### 评估指标

```python
def evaluate_trajectory_prediction(predicted_trajectory, true_trajectory):
    return {
        'frechet_distance': frechet_dist,
        'endpoint_error': endpoint_err,
        'mean_distance': mean_dist,
        'median_distance': median_dist,
        'prediction_distance': total_dist
    }
```

---

## 文件结构

```
mixtraj-h3-maritime-forecasting/
├── scripts/
│   ├── generate_synthetic_data.py  # Step 1a: 生成含异常数据
│   ├── data_cleaner.py             # Step 1b: 6步清洗
│   ├── tokenizer_pipeline.py       # Step 2-4: Tokenization
│   ├── trainer.py                  # Step 5: 训练
│   ├── predictor.py                # Step 6-8: 预测 + 还原 + 评估
│   ├── main_pipeline.py            # 完整流程
│   └── run_demo.py                 # 简版演示
│
├── src/mixtraj/
│   ├── __init__.py
│   ├── h3_tokenizer.py             # Step 2-4, Step 7: Tokenizer
│   ├── model.py                    # Step 5-6: MixTRAJ 模型
│   ├── cleaner.py                  # Step 1: 清洗工具
│   ├── evaluate.py                 # Step 8: 评估
│   ├── data.py                     # 数据工具
│   └── utils.py                    # 通用工具
│
├── data/
│   ├── raw/                        # Step 1a 输出
│   │   └── raw_trajectories.json
│   ├── cleaned/                    # Step 1b 输出
│   │   └── cleaned_trajectories.json
│   ├── tokenized/                  # Step 2-4 输出
│   │   ├── tokenized_trajectories.json
│   │   └── vocabulary.json
│   ├── models/                     # Step 5 输出
│   │   ├── mixtraj_final.pt
│   │   └── model_step_*.pt
│   └── results/                    # Step 6-8 输出
│       └── prediction_results.json
│
├── docs/specs/
│   └── 2026-05-13-mixtraj-pipeline-design.md
│
├── requirements.txt
├── README.md
├── INSTALL.md
├── IMPLEMENTATION_PLAN.md
└── PAPER_CODE_MAPPING.md (本文档)
```

---

## 使用流程

### 快速开始

```bash
# 1. 完整流程 (推荐)
python scripts/main_pipeline.py

# 2. 分步运行
python scripts/generate_synthetic_data.py    # 生成数据
python scripts/data_cleaner.py               # 清洗
python scripts/tokenizer_pipeline.py         # Token化
python scripts/trainer.py                    # 训练
python scripts/predictor.py                  # 预测+评估
```

---

## 已知差异与简化

| 项 | 论文 | 本代码 | 备注 |
|----|------|--------|------|
| 数据集 | 真实 AIS 数据 | 模拟数据 | 真实数据可能更大更真实 |
| 训练步数 | 175k | 1000 | 演示用，可调大 |
| Batch Size | 未说明 | 4 | 可根据显存调整 |
| RMSNorm | 是 | LayerNorm | 简单替代，功能相似 |
| 数据规模 | ~40亿 tokens | ~150条轨迹 | 演示用 |

---

## 验证清单

- [x] Step 1: 数据生成 + 6步清洗
- [x] Step 2: 经纬度 -> H3 cell
- [x] Step 3: H3 -> pseudo-octal -> 270-token
- [x] Step 4: 序列切分
- [x] Step 5: CLM 训练
- [x] Step 6: 自回归生成
- [x] Step 7: Token -> H3 -> 经纬度
- [x] Step 8: Frechet Distance 评估
- [x] 论文配置复现: vocab=270, hidden=1024, layers=10, heads=16, experts=8
- [x] Grouped Query Attention (GQA)
- [x] MoE top-2 routing
- [x] Sliding window attention

---

**文档结束**
