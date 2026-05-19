# Findings

## 1. 当前数据路径关系

- `generate_synthetic_splits.py` 输出到 `data/<dataset_dir>/T{n}_P{m}_{timestamp}/`
- 输出内容：`train.json`, `val.json`, `test.json`, `raw_trajectories.json`, `cleaning_stats.json`, `split_stats.json`
- 训练脚本 `run_training.py` 通过 YAML config 中的 `data.train_path/val_path/test_path` 加载
- 路径是写死在 YAML 配置文件中的，每次数据切分后需手动修改

## 2. datalist.json 设计

位置：`data/datalist.json`
格式：
```json
[
    {
        "name": "T50_P150_2026-05-18_143052",
        "path": "E:/FILE/论文/code/mixtraj-h3-maritime-forecasting/data/synthetic/T50_P150_2026-05-18_143052",
        "n_trajectories": 50,
        "points_per_trajectory": 150,
        "created_at": "2026-05-18 14:30:52"
    }
]
```

## 3. 受影响的文件和行号

| 文件 | 需修改内容 |
|------|-----------|
| generate_synthetic_splits.py | 追加注册到 datalist.json |
| run_training.py | 添加 --dataset_dir参数，自动推导三个split文件 |
| config.py | DEFAULT_CONFIG 中 data 节不需要硬编码具体路径 |
| demo_config.yaml | 更新注释 |
| full_training_paper.yaml | 更新注释 |
| webapp/backend/main.py | 添加 /api/datasets + 训练接口传 dataset_dir |
| webapp/backend/training_service.py | 接受 dataset_dir 参数 |
| webapp/frontend/index.html | 添加数据集选择下拉框 |
| webapp/frontend/js/app.js | 数据集选择交互逻辑 |
| docs/TRAINING_INFERENCE_GUIDE.md | 更新文档 |
