# MixTRAJ 变更日志

**状态**: 完成 (2026-05-15)

---

## [已完成] 2026-05-13

### Phase 1: 数据处理

- [x] `scripts/generate_synthetic_data.py` — 带异常注入的合成轨迹生成
- [x] `src/mixtraj/cleaner.py` — DBSCAN聚类、速度计算、重复检测
- [x] `scripts/data_cleaner.py` — 6步清洗主流程

### Phase 2: Tokenization

- [x] `src/mixtraj/h3_tokenizer.py` — H3 pseudo-octal 编码
- [x] `scripts/tokenizer_pipeline.py` — Token化流程

### Phase 3: 模型

- [x] `src/mixtraj/model.py` — MixTRAJ (MoE + GQA + Sliding Window)
- [x] `scripts/trainer.py` → 已统一为 `run_training.py`
- [x] `scripts/predictor.py` → 已统一为 `generation.py`

### Phase 4: 集成

- [x] `scripts/main_pipeline.py` — 完整流程入口
- [x] `scripts/run_demo.py` — 快速演示
- [x] `scripts/run_training.py` — 推荐训练脚本
- [x] `scripts/run_visualization.py` — 可视化生成

---

## [已废弃]

- `scripts/trainer.py` — 废弃，使用 `run_training.py`
- `scripts/predictor.py` — 废弃，功能已整合
- `scripts/simple_visualize.py` — 废弃，使用 `run_visualization.py`
- `scripts/visualization.py` — 废弃，使用 `run_visualization.py`

---

## 验证清单

- [x] Step 1: 数据生成 + 6步清洗
- [x] Step 2: 经纬度 -> H3 cell
- [x] Step 3: H3 -> pseudo-octal -> 270-token
- [x] Step 4: 序列切分
- [x] Step 5: CLM 训练
- [x] Step 6: 自回归生成
- [x] Step 7: Token -> H3 -> 经纬度
- [x] Step 8: Fréchet Distance 评估
- [x] 论文配置复现
