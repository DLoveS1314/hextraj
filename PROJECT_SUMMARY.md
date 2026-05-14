# MixTRAJ 论文代码复现项目总结

## 项目信息

- **论文标题**: Enhancing Maritime Trajectory Forecasting via H3 Index and Causal Language Modelling
- **复现类型**: 非官方复现（论文源码未公开）
- **项目路径**: `code/mixtraj-h3-maritime-forecasting/`
- **完成时间**: 2026-05-13

## 已实现功能

### ✅ 核心模块

1. **H3 Tokenizer** (`src/mixtraj/h3_tokenizer.py`)
   - H3 resolution 10 空间索引
   - Pseudo-octal 编码（简化版）
   - 轨迹到 token 序列转换
   - 词表大小：270 tokens

2. **MixTRAJ 模型** (`src/mixtraj/model.py`)
   - 简化版 Mixtral MoE 架构
   - Causal Language Modelling
   - 配置参数:
     - vocab_size: 270
     - hidden_size: 256 (演示版) / 1024 (论文版)
     - n_layers: 4 (演示版) / 10 (论文版)
     - n_heads: 16
     - n_kv_heads: 8 (grouped-query attention)
     - n_experts: 8
     - experts_per_token: 2
     - sliding_window: 256

3. **数据生成器** (`src/mixtraj/data.py`)
   - 合成 AIS 轨迹生成
   - 模拟船舶运动模式
   - 训练样本创建

4. **评估模块** (`src/mixtraj/evaluate.py`)
   - Fréchet distance 计算
   - Haversine 距离
   - 轨迹预测评估指标

### ✅ 脚本文件

- `scripts/run_demo.py`: 演示运行脚本
- `scripts/generate_synthetic_data.py`: 模拟数据生成

### ✅ 配置文件

- `requirements.txt`: Python 依赖
- `README.md`: 项目说明
- `INSTALL.md`: 安装指南

## 与论文的差异

| 方面 | 论文实现 | 本复现 |
|---|---|---|
| 数据来源 | 法国海军专有 AIS 数据 (170 万 + 轨迹) | 模拟合成数据 |
| 模型规模 | hidden_size=1024, 10 layers | hidden_size=256, 4 layers (演示) |
| 训练数据 | 3200 万 H3 cells, 40 亿 tokens | 模拟生成 |
| 评估数据集 | TrAISformer 评估集 | 待实现 |
| 计算资源 | NVIDIA RTX 4090 | 本地 CPU/可用 GPU |

## 使用方法

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行演示

```bash
python scripts/run_demo.py
```

### 3. 生成模拟数据

```bash
python scripts/generate_synthetic_data.py
```

## 核心创新点

1. **空间表示创新**: 将连续经纬度转换为 H3 六边形索引
2. **Pseudo-octal 编码**: 保留 H3 层级结构的紧凑 token 表示
3. **轨迹即语言**: 将轨迹预测重构为 causal language modelling 问题
4. **Fréchet 评估**: 使用曲线相似度而非逐点误差

## 下一步扩展

- [ ] 添加真实 AIS 数据加载器
- [ ] 实现完整的论文配置（hidden_size=1024）
- [ ] 添加训练循环和验证
- [ ] 实现 TrAISformer 对比实验
- [ ] 添加可视化模块
- [ ] 支持 GPU 训练

## 技术细节

### H3 Tokenization 流程

```
经纬度 (lat, lon) 
  ↓
H3 Cell (resolution 10)
  ↓
Pseudo-octal 编码
  ↓
Token ID (0-269)
```

### 模型架构

```
Input Tokens (270 vocab)
  ↓
Embedding (hidden_size)
  ↓
Transformer Blocks × N
  ├── Sliding Window Attention
  ├── MoE Layer (8 experts)
  └── LayerNorm
  ↓
Output Logits (270 vocab)
```

## 参考资源

- 论文研读报告：`temp/H3_Maritime_Trajectory/Enhancing Maritime Trajectory Forecasting via H3 Index and Causal Language Modelling CLM_Drapier_研读报告.md`
- H3 文档：https://h3geo.org/
- Mixtral 架构：https://arxiv.org/abs/2401.04088

## 联系与贡献

本项目为学术复现用途，代码结构清晰，便于扩展和实验。
