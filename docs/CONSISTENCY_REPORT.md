# MixTRAJ 代码与论文一致性对比

## 当前结论

本工程是非官方最小复现。它已经跑通论文的核心闭环：

```text
AIS/GNSS 经纬度 -> H3 resolution 10 cell -> pseudo-octal token IDs
-> causal language model 训练/生成 -> token IDs 反解码为 H3 cell centroid
-> Fréchet / Haversine 轨迹评估
```

官方源码未公开，真实法国海军 AIS 数据不可获取，因此本工程使用合成轨迹数据和小模型验证方法链条，不复刻论文的完整 220M 参数训练结果。

## 与论文一致的部分

| 论文步骤 | 论文方法 | 当前代码 | 状态 |
|---|---|---|---|
| Step 2 | `lat/lon -> H3 cell`，resolution 10 | `src/mixtraj/h3_tokenizer.py::latlng_to_h3` | 已实现 |
| Step 3 | H3 64-bit identifier 转 pseudo-octal 表示 | `h3_to_pseudo_octal`，通过论文示例 `8a39690b4747fff -> 1c551026435077777` 校验 | 已实现 |
| Step 3 | pseudo-octal 片段映射为 270-token vocabulary | `create_pseudo_octal_mapping`，包含 special tokens、base-cell tokens、15 层 resolution digit tokens 和 reserved tokens | 已实现 |
| Step 4 | token 序列切块 | `chunk_sequence` 与 `data.create_training_samples` | 已实现 |
| Step 5 | causal language modelling next-token prediction | `src/mixtraj/model.py::MixTRAJ.forward` | 已实现 |
| Step 6 | 自回归生成 | `MixTRAJ.generate`；demo 另提供 token grammar constrained generation | 已实现 |
| Step 7 | predicted tokens -> pseudo-octal -> H3 -> lat/lon | `pseudo_octal_to_h3`、`decode_cell_token_ids`、`decode_token_sequence` | 已实现 |
| Step 8 | Fréchet distance + Haversine distance | `src/mixtraj/evaluate.py` | 已实现 |

## 关键修正

之前的旧实现中存在一个容易误导的简化：把一个 H3 cell 近似映射成一个 token，甚至通过 hash 压到 270 类。现在已修正为论文中更准确的表示方式：

```text
一个 H3 cell = 1 个 base-cell token + 15 个 resolution-level digit tokens
```

因此 `270` 表示 tokenizer vocabulary size，不表示 270 个 H3 cell。

论文示例已通过 smoke test：

```text
8a39690b4747fff -> 1c551026435077777 -> 8a39690b4747fff
```

## 仍然简化的部分

| 方面 | 论文 | 当前复现 |
|---|---|---|
| 数据 | 1,731,686 条清洗轨迹、约 32M H3 cells、约 4B tokens | 合成 AIS/GNSS 轨迹 |
| 模型规模 | hidden size 1024、10 layers、约 220M 参数 | demo 默认 hidden size 256、4 layers、约 9.3M 参数 |
| 训练 | 175,000 steps，RTX 4090 | demo 默认 10 steps，用于 smoke run |
| 基线 | Kalman、TrAISformer | 未复刻完整基线 |
| 不确定性 | 30 条生成轨迹 consensus | 当前 demo 未完整实现 consensus 可视化 |

## 验证命令

本轮使用用户指定环境运行：

```powershell
D:\conda_envs\torch-cu126\python.exe scripts\run_demo.py
D:\conda_envs\torch-cu126\python.exe -m unittest discover -s tests
```

输出文件：

```text
outputs/metrics.json
outputs/demo_predictions.json
outputs/mixtraj_demo.pt
```

## 后续扩展

1. 接入真实 AIS CSV/Parquet 数据加载与清洗。
2. 增加 physical constraints，避免生成穿陆、异常急转或速度不可能轨迹。
3. 增加 multi-sample consensus 和可视化。
4. 在 GPU 上放大模型规模并增加训练步数。
5. 复刻 TrAISformer 对比实验和更多评价指标。
