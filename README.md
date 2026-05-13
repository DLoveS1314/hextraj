# hextraj

该工程是对 PDF 专利《一种采用六边形格网的多层次轨迹预测方法》的 Python 复现。

核心思路：使用 H3 六边形全球离散格网，将连续经纬度轨迹离散化为多层级 token
（格式 `cell|in_edge|out_edge`），每个分辨率作为一个语料库，分别训练 PyTorch LSTM
进行下一 token 预测。预测时自顶向下进行：粗粒度层的结果通过空间连续性和父格网匹配
约束细粒度层的候选。

## 实现结构

```
hextraj/
├── pyproject.toml              # 包配置、入口点
├── configs/default.json        # 默认超参数
│
├── data/
│   ├── synthetic/              # 生成的合成轨迹 CSV
│   └── processed/              # 清洗后的 CSV 和 H3 token 语料
│
├── artifacts/
│   ├── models/                 # 训练好的 .pt 模型 + 词表 + 训练历史
│   └── figures/                # 预测叠加图
│
└── src/hextraj/
    ├── __init__.py
    ├── cli.py                  # 入口：6 个子命令
    ├── synthetic.py            # 生成合成轨迹（含异常点、时间中断）
    ├── preprocess.py           # Z-score 异常检测、运动特征、轨迹分段
    ├── hexgrid.py              # H3 封装：经纬度→cell、父层、邻域、边界、距离
    ├── encode.py               # 多分辨率 token 化：cell|in_edge|out_edge、<los>、<eos>
    ├── corpus.py               # 词表构建、滑动窗口 PyTorch Dataset
    ├── model.py                # Embedding + LSTM + Linear 语言模型
    ├── train.py                # 按分辨率训练循环（训练/验证切分）
    ├── constraints.py          # 空间连续性、父格网匹配、候选打分
    ├── predict.py              # 自顶向下多层预测
    ├── evaluate.py             # perplexity、top-1/5 accuracy、grid-distance MSE
    └── visualize.py            # matplotlib 绘制真实轨迹 + 预测六边形叠加图
```

## 流水线流程

```
                      ┌──────────────────────┐
                      │  CSV 数据             │
                      │  （合成或真实）        │
                      └──────────┬───────────┘
                                 │
                                 ▼
                      ┌──────────────────────┐
                      │  preprocess.py        │
                      │  · Z-score 异常点     │
                      │  · 时间/航向变化率    │
                      │  · 按时间间隔分段     │
                      └──────────┬───────────┘
                                 │
                                 ▼
                      ┌──────────────────────┐
                      │  encode.py            │
                      │  · 每层 H3 cell       │
                      │  · 进入/离开边        │
                      │  · <eos>/<los> 标记   │
                      └──────────┬───────────┘
                         ┌───────┴───────┐
                         ▼               ▼
                   ┌──────────┐   ┌──────────┐
                   │ res=5    │   │ res=6    │  （每层一个 JSONL）
                   │ 语料     │   │ 语料     │
                   └────┬─────┘   └────┬─────┘
                        │              │
                        ▼              ▼
                   ┌──────────┐   ┌──────────┐
                   │train.py  │   │train.py  │
                   │ LSTM #5  │   │ LSTM #6  │
                   └────┬─────┘   └────┬─────┘
                        │              │
                        ▼              ▼
              ┌─────────────────────────────┐
              │ predict.py                  │
              │ 1. 取观测点最后 N 个点       │
              │ 2. 每层编码为历史 token      │
              │ 3. 自顶向下预测：            │
              │    粗→细 步长按 /3 递缩     │
              │ 4. 每步 top-k → 过滤        │
              │    · 空间连续性              │
              │    · 父格网匹配              │
              └─────────────────────────────┘
                        │
                        ▼
              ┌──────────────────────┐
              │ evaluate.py          │
              │ perplexity、top-1/5  │
              │ grid-distance MSE    │
              └──────────────────────┘
```

## 如何运行

### 1. 激活 conda 环境并安装

```powershell
conda activate myenvs
pip install -e .
```

### 2. 生成合成轨迹（无需真实数据）

```powershell
python -m hextraj.cli generate-synthetic --out data/synthetic/tracks.csv --n-tracks 300
```

| 参数             | 默认值  | 说明                     |
|------------------|---------|--------------------------|
| `--n-tracks`     | 300     | 合成轨迹条数              |
| `--min-points`   | 120     | 每条轨迹最少点数           |
| `--max-points`   | 320     | 每条轨迹最多点数           |
| `--seed`         | 42      | 随机种子                  |
| `--anomaly-rate` | 0.01    | 异常点比例                |
| `--gap-rate`     | 0.02    | 出现时间中断的概率         |

### 3. 预处理（清洗 + 分段）

```powershell
python -m hextraj.cli preprocess --input data/synthetic/tracks.csv --out data/processed/tracks_clean.csv
```

去除 Z-score 超过阈值（默认 3.0）的异常点，推导速度/航向变化等运动特征，
当 `time_delta > 600` 秒时切分新的轨迹段。

### 4. 编码为分层 H3 token 语料

```powershell
python -m hextraj.cli encode --input data/processed/tracks_clean.csv --top-res 5 --finest-res auto --out data/processed/corpus
```

- `--top-res`   ：最粗 H3 分辨率（默认 5）
- `--finest-res`：`auto`（自动选择，基于每 cell 点数）或具体整数，如 7

输出：每层一个 `res_{N}.jsonl` + `metadata.json`。

### 5. 逐层训练 LSTM 模型

```powershell
python -m hextraj.cli train --corpus data/processed/corpus --out artifacts/models --epochs 10
```

| 参数              | 默认值  | 说明                     |
|-------------------|---------|--------------------------|
| `--epochs`        | 5       | 每层训练轮数              |
| `--batch-size`    | 20      | 批大小                    |
| `--seq-len`       | 35      | LSTM 输入窗口（BPTT 步长）|
| `--embedding-dim` | 50      | 嵌入维度                  |
| `--hidden-dim`    | 50      | LSTM 隐藏层维度           |
| `--num-layers`    | 2       | LSTM 层数                 |
| `--dropout`       | 0.2     | Dropout 率                |
| `--learning-rate` | 0.001   | Adam 学习率               |
| `--device`        | 自动    | `cpu`、`cuda` 或留空自动  |

每层输出：`res_{N}.pt`、`res_{N}_vocab.json`、`res_{N}_history.json`。

### 6. 评估已训练的模型

```powershell
python -m hextraj.cli evaluate --corpus data/processed/corpus --models artifacts/models
```

输出每层的 perplexity、top-1 accuracy、top-5 accuracy。

### 7. 对单条轨迹进行预测

```powershell
python -m hextraj.cli predict --input data/processed/tracks_clean.csv --track-id T0001 --models artifacts/models --steps 50 --out artifacts/figures/pred.png
```

| 参数                  | 默认值     | 说明                         |
|-----------------------|------------|------------------------------|
| `--track-id`          | 必填       | 要预测的轨迹编号              |
| `--steps`             | 50         | 预测未来 token 数             |
| `--observed-points`   | 30         | 使用最近 N 个点作为历史       |
| `--top-k`             | 5          | 每步候选数                    |
| `--out`               | 无         | 叠加图保存路径（PNG）         |
| `--predictions-out`   | 无         | 预测结果 JSON 保存路径        |

输出：命令行打印每层预测 token JSON + 叠加图（真实轨迹线 + 预测六边形多边形）。

## 端到端冒烟测试（30 条轨迹，2 个 epoch）

```powershell
conda activate myenvs
pip install -e .
python -m hextraj.cli generate-synthetic --out data/synthetic/smoke_tracks.csv --n-tracks 30 --min-points 50 --max-points 80
python -m hextraj.cli preprocess --input data/synthetic/smoke_tracks.csv --out data/processed/smoke_clean.csv
python -m hextraj.cli encode --input data/processed/smoke_clean.csv --top-res 5 --finest-res 6 --out data/processed/smoke_corpus
python -m hextraj.cli train --corpus data/processed/smoke_corpus --out artifacts/models --epochs 2 --batch-size 8
python -m hextraj.cli evaluate --corpus data/processed/smoke_corpus --models artifacts/models
python -m hextraj.cli predict --input data/processed/smoke_clean.csv --track-id T0001 --models artifacts/models --steps 50 --out artifacts/figures/smoke_pred.png
```

## 使用真实轨迹数据

准备包含以下列的 CSV：

```
track_id,timestamp,lon,lat,speed,heading,altitude
```

- `track_id` ：轨迹或目标编号
- `timestamp`：ISO 8601 时间字符串或 Unix 秒
- `lon, lat` ：WGS84 经度 / 纬度
- `speed, heading, altitude` ：可选（可为空）

然后从 `preprocess` 命令开始运行同一流程。

## 依赖库

| 包            | 用途                                  |
|---------------|---------------------------------------|
| h3            | 六边形全球离散格网索引                  |
| torch         | LSTM 语言模型                          |
| pandas        | 轨迹数据处理                           |
| numpy         | 数值计算                               |
| shapely       | 轨迹与六边形边界的几何求交（进入/离开边）|
| pyproj        | 局部方位投影（用于稳定几何计算）        |
| scikit-learn  | 训练/验证集切分                        |
| matplotlib    | 预测叠加图绘制                         |