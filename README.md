# MixTRAJ: Maritime Trajectory Forecasting via H3 Index and CLM

非官方复现论文：Enhancing Maritime Trajectory Forecasting via H3 Index and Causal Language Modelling (CLM)

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

运行演示：

```bash
python scripts/run_demo.py
```

## 运行状态

- 非官方最小复现已跑通，使用合成 AIS/GNSS 轨迹验证 H3 tokenization、CLM 训练、生成和轨迹评估闭环。
- 已生成 `outputs/metrics.json` 和 `outputs/demo_predictions.json`。
- 详见 [INSTALL.md](INSTALL.md) 安装指南。

## 项目结构

```
mixtraj-h3-maritime-forecasting/
├── src/mixtraj/
│   ├── __init__.py
│   ├── h3_tokenizer.py      # H3 index 转换与 pseudo-octal 编码
│   ├── model.py             # 简化版 Mixtral MoE CLM
│   └── data.py              # 数据加载与处理
├── scripts/
│   ├── run_demo.py          # 演示入口
│   └── generate_synthetic_data.py  # 模拟数据生成
├── data/synthetic/          # 模拟数据
├── outputs/                 # 输出结果
└── requirements.txt
```

## 核心方法

1. **H3 Index 空间离散化**: 将 lat/lon 坐标转换为 H3 resolution 10 六边形 cell
2. **Pseudo-octal 表示**: 将 H3 cell 编码为 base-cell token 与 resolution-level digit tokens，词表大小保持为 270
3. **Causal Language Modelling**: 使用简化版 Mixtral MoE 架构自回归预测未来轨迹

## 当前 Demo 输出

最后一次验证命令：

```bash
python scripts/run_demo.py
```

关键输出保存在：

- `outputs/metrics.json`: loss、生成 token 数、Fréchet distance、endpoint error、平均/中位距离误差。
- `outputs/demo_predictions.json`: 预测 token、真值 token、预测轨迹和真值轨迹样例。
- `outputs/mixtraj_demo.pt`: demo 训练后的轻量模型权重。

## 与论文原实现的差异

- 使用 PyTorch 实现简化版模型（论文使用未公开的法国海军数据）
- 使用模拟数据进行演示（论文数据不可公开）
- 模型规模缩小以适应本地运行
- 当前 demo 的预测轨迹还原用于 smoke metric，不等同于论文完整 H3 cell 反编码实现
