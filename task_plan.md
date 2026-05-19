# Task Plan: 数据集路径统一管理

## 目标

1. `generate_synthetic_splits.py` 输出目录带时间戳和属性，同时注册到 `datalist.json` ✅
2. `run_training.py` 添加 `--dataset_dir` 参数，优先级高于配置文件 ✅
3. Web 前端启动训练时展示数据集下拉框，从 `datalist.json` 读取 ✅
4. 所有受影响位置同步修改 ✅

## 设计决策

- **不使用自动发现**：用户手动修改 config 或通过 CLI `--dataset_dir` 指定
- `--dataset_dir` 指向一个目录，自动寻找目录下的 `train.json`/`val.json`/`test.json`
- `datalist.json` 放在 `data/` 目录下，记录所有可用数据集
- `generate_synthetic_splits.py` 输出时自动注册到 `datalist.json`

---

## Phase 1: generate_synthetic_splits.py 注册到 datalist.json ✅

- [x] 输出目录已带时间戳和属性
- [x] 生成后追加记录到 `data/datalist.json`
- [x] 移除了不需要的 `latest_paths.yaml`

## Phase 2: run_training.py 添加 --dataset_dir 参数 ✅

- [x] 添加 `--dataset_dir` argparse 参数
- [x] 当指定 `--dataset_dir` 时，自动推导 train/val/test 路径
- [x] 优先级：CLI --dataset_dir > YAML config > DEFAULT_CONFIG

## Phase 3: 前端训练启动添加数据集下拉框 ✅

- [x] 后端 API `/api/datasets` 读取 `datalist.json`
- [x] schemas.py 添加 dataset_dir 字段
- [x] training_service.py 接受并传递 dataset_dir
- [x] main.py 添加 /api/datasets，传递 dataset_dir
- [x] data_service.py 添加 list_datasets()
- [x] 前端 api.js 添加 getDatasets()
- [x] 前端 index.html 添加数据集下拉框
- [x] 前端 app.js 加载数据集列表、传递 dataset_dir

## Phase 4: 清理其他受影响位置 ✅

- [x] config.py DEFAULT_CONFIG 保持不变（作为兜底默认值）
- [x] YAML 配置文件保持不变（用户手动修改）
- [x] docs/TRAINING_INFERENCE_GUIDE.md 添加 1.6 节

## 变更文件清单

| 文件 | 变更内容 |
|------|---------|
| scripts/generate_synthetic_splits.py | 移除 latest_paths.yaml，新增 datalist.json 注册 |
| scripts/run_training.py | 新增 --dataset_dir 参数，自动推导 train/val/test 路径 |
| webapp/backend/schemas.py | TrainingRunRequest 新增 dataset_dir 字段 |
| webapp/backend/training_service.py | start_run() 接受并传递 dataset_dir |
| webapp/backend/main.py | 修复 /api/training/configs 绑定；新增 /api/datasets；传递 dataset_dir |
| webapp/backend/data_service.py | 新增 list_datasets() |
| webapp/frontend/js/api.js | 新增 getDatasets() |
| webapp/frontend/index.html | 训练区域新增数据集下拉框 |
| webapp/frontend/js/app.js | 加载数据集列表；发送 dataset_dir |
| docs/TRAINING_INFERENCE_GUIDE.md | 新增 1.6 节 |
