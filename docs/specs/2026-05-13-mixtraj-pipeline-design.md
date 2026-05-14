# MixTRAJ 论文流程完整实现设计文档

**日期**: 2026-05-13  
**作者**: MixTRAJ Code Reproduction Team  
**版本**: v1.0

---

## 1. 项目概述

本文档描述如何按照论文《Enhancing Maritime Trajectory Forecasting via H3 Index and Causal Language Modelling》的完整9步流程，实现一个可运行的船舶轨迹预测系统。

### 1.1 论文核心流程

```
Step 1: AIS数据清洗 (6步)          ← 数据质量控制
Step 2: 经纬度 → H3 cell         ← 空间离散化
Step 3: H3 → pseudo-octal token   ← Token化
Step 4: 序列chunking             ← 长度控制
Step 5: CLM训练                   ← 模型学习
Step 6: CLM推理 (自回归生成)       ← 轨迹预测
Step 7: Token → H3 → 经纬度        ← 结果还原 ⚠️ 原代码缺失
Step 8: Frechet distance评估       ← 质量评估
Step 9: 多采样consensus (可选)     ← 不确定性估计
```

---

## 2. 系统架构

### 2.1 文件结构

```
mixtraj-h3-maritime-forecasting/
├── scripts/
│   ├── generate_synthetic_data.py      # Step 1: 生成带异常的原始数据
│   ├── data_cleaner.py                 # Step 1: 6步清洗流程
│   ├── tokenizer_pipeline.py          # Step 2-4: Token化流程
│   ├── trainer.py                     # Step 5: 完整训练
│   ├── predictor.py                   # Step 6-7: 预测 + 还原
│   ├── main_pipeline.py               # 串联所有流程
│   └── run_demo.py                    # 简版演示（保留）
│
├── src/mixtraj/
│   ├── __init__.py
│   ├── h3_tokenizer.py                # Step 2-3, Step 7: 核心tokenization
│   ├── data.py                        # 数据生成基础
│   ├── model.py                       # Step 5-6: MixTRAJ模型
│   ├── evaluate.py                    # Step 8: 评估指标
│   ├── cleaner.py                     # Step 1: 清洗工具函数
│   └── utils.py                       # 通用工具
│
├── data/
│   ├── raw/                           # 原始数据（含异常）
│   │   └── raw_trajectories.json
│   ├── cleaned/                       # 清洗后数据
│   │   └── cleaned_trajectories.json
│   ├── tokenized/                     # Token化数据
│   │   └── tokenized_trajectories.json
│   └── models/                        # 训练模型
│       └── mixtraj_model.pt
│
├── docs/
│   └── specs/
│       └── 2026-05-13-mixtraj-pipeline-design.md  # 本文档
│
└── CONSISTENCY_REPORT.md              # 论文-代码一致性报告
```

---

## 3. 模块详细设计

### 3.1 数据生成模块 (Step 1 - 异常注入)

**文件**: `scripts/generate_synthetic_data.py`

#### 3.1.1 功能

生成模拟的AIS船舶轨迹数据，并注入4类异常：
1. **Position Teleportation**: 船舶位置突然跳到几十公里外
2. **Erratic Jumps**: 短时间内频繁小幅跳动
3. **Duplicate Timestamps**: 同一时间戳多个位置
4. **Zero Speed**: SOG=0但船在移动

#### 3.1.2 参数配置

```python
# 异常注入概率
ANOMALY_CONFIG = {
    'teleportation_prob': 0.05,      # 5%概率发生teleportation
    'erratic_jump_prob': 0.10,      # 10%概率发生erratic jumps
    'duplicate_prob': 0.08,         # 8%概率发生duplicate
    'zero_speed_prob': 0.15         # 15%概率发生zero speed
}

# 轨迹参数
TRAJECTORY_CONFIG = {
    'n_trajectories': 1000,         # 轨迹数量
    'points_per_trajectory': 150,   # 每条轨迹点数
    'time_interval': 60,            # 时间间隔(秒)
    'area_bounds': (48.0, -6.0, 52.0, 2.0),  # 英吉利海峡
    'speed_range': (5.0, 25.0)      # 速度范围(节)
}
```

#### 3.1.3 数据格式

```json
{
  "metadata": {
    "n_trajectories": 1000,
    "points_per_trajectory": 150,
    "area_bounds": [48.0, -6.0, 52.0, 2.0],
    "time_interval": 60,
    "h3_resolution": 10,
    "anomaly_types": ["teleportation", "erratic_jumps", "duplicates", "zero_speed"]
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
        {
          "timestamp": 1691443260,
          "lat": 52.8,
          "lon": 3.2,
          "sog": 15.0,
          "cog": 45.0,
          "anomaly_type": "teleportation"
        }
      ]
    }
  ]
}
```

---

### 3.2 数据清洗模块 (Step 1 - 6步清洗)

**文件**: `scripts/data_cleaner.py`  
**依赖**: `src/mixtraj/cleaner.py`

#### 3.2.1 清洗流程

```
Step 1.1: Level-1 DBSCAN (epsilon=10)
          → 过滤全局离群点

Step 1.2: 按MMSI分组排序
          → 删除重复时间戳

Step 1.3: 删除SOG=0的静止点
          → Level-2 DBSCAN (epsilon=0.1)

Step 1.4: 过滤centroid距离<15m的cluster
          → 移除GNSS抖动

Step 1.5: 计算相邻点速度
          → 速度>100km/h视为teleportation

Step 1.6: 丢弃teleportation轨迹
```

#### 3.2.2 DBSCAN参数

```python
CLEANING_CONFIG = {
    'level1_dbscan': {
        'eps': 10,              # 10km (度，约等于10km)
        'min_samples': 5
    },
    'level2_dbscan': {
        'eps': 0.1,            # 0.1度（约等于11km）
        'min_samples': 3,
        'centroid_distance_threshold': 15  # 15米
    },
    'speed_threshold': 100,    # 100 km/h
    'duplicate_time_threshold': 1  # 1秒内视为重复
}
```

#### 3.2.3 清洗统计

```json
{
  "metadata": {
    "n_trajectories": 800,
    "original_n_trajectories": 1000,
    "cleaning_stats": {
      "removed_by_level1_dbscan": 50,
      "removed_duplicates": 100,
      "removed_zero_speed": 30,
      "removed_erratic": 20,
      "removed_teleportation": 0
    },
    "retention_rate": 0.80
  },
  "trajectories": [...]
}
```

---

### 3.3 H3 Tokenizer模块 (Step 2-3, Step 7)

**文件**: `src/mixtraj/h3_tokenizer.py`

#### 3.3.1 Step 2: 经纬度 → H3 Cell

```python
def latlng_to_h3(lat: float, lon: float) -> str:
    """使用h3.latlng_to_cell()将经纬度转换为H3 cell"""
    h3_cell = h3.latlng_to_cell(lat, lon, resolution=10)
    return h3_cell
```

#### 3.3.2 Step 3: H3 → Pseudo-octal (核心创新)

**论文方法**:
```
H3 cell (64-bit) 
  → 丢弃前12 bits
  → Base cell: 2字符hex
  → 每层resolution: 1位octal digit (0-6)
  → 映射到270 token词表
```

**固定映射表**:

```python
def create_pseudo_octal_mapping():
    """
    创建pseudo-octal到270 token的固定映射表
    
    Pseudo-octal格式: "B{base_cell:02d}R0{digit}R1{digit}...R9{digit}"
    Base cell: 00-122 (123个可能值)
    每层resolution有7种可能(0-6)
    Resolution 10: 7^10 = 282475249种组合
    
    但论文只用了270个token，需要统计实际出现的组合
    """
    # 实现时需要遍历所有可能的H3 cell，
    # 将其转换为pseudo-octal，
    # 建立映射表
```

#### 3.3.3 Step 7: Token → 经纬度 (缺失，需补充)

```python
def token_to_latlng(token_id: int) -> Tuple[float, float]:
    """
    将token ID还原为经纬度坐标
    
    论文方法:
    1. 270 token → pseudo-octal string (反向映射)
    2. pseudo-octal → H3 64-bit int (解码)
    3. h3.int_to_str() → H3 cell string
    4. h3.cell_to_latlng() → (lat, lon)
    """
    # 需要实现反向映射
```

#### 3.3.4 Token化流程

```python
class H3Tokenizer:
    def __init__(self, resolution: int = 10):
        self.resolution = resolution
        self.vocab_size = 270
        
        # 创建pseudo-octal到token的映射表
        self._pseudo_octal_to_token = create_pseudo_octal_mapping()
        self._token_to_pseudo_octal = {v: k for k, v in self._pseudo_octal_to_token.items()}
        
    def encode(self, lat: float, lon: float) -> int:
        """经纬度 → token ID"""
        h3_cell = self.latlng_to_h3(lat, lon)
        pseudo_octal = self.h3_to_pseudo_octal(h3_cell)
        return self._pseudo_octal_to_token[pseudo_octal]
    
    def decode(self, token_id: int) -> Tuple[float, float]:
        """token ID → 经纬度"""
        pseudo_octal = self._token_to_pseudo_octal[token_id]
        h3_int = self.pseudo_octal_to_h3_int(pseudo_octal)
        h3_cell = h3.int_to_str(h3_int)
        lat, lon = h3.cell_to_latlng(h3_cell)
        return lat, lon
```

---

### 3.4 模型模块 (Step 5-6)

**文件**: `src/mixtraj/model.py`

#### 3.4.1 论文模型配置

```python
MIXTRAJ_CONFIG = {
    'vocab_size': 270,
    'hidden_size': 1024,          # 论文: 1024
    'n_layers': 10,               # 论文: 10
    'n_heads': 16,                # 论文: 16
    'n_kv_heads': 8,              # 论文: 8 (grouped-query attention)
    'n_experts': 8,               # 论文: 8
    'experts_per_token': 2,       # 论文: 2 (top-2 routing)
    'sliding_window': 256,        # 论文: 256
    'max_seq_len': 2560,          # 论文: 2560
    'intermediate_size': 4096,    # 论文: 1024 * 4
    'rope_theta': 10000.0         # RoPE配置
}
```

#### 3.4.2 MoE实现

```python
class MoELayer(nn.Module):
    def __init__(self, hidden_size, num_experts=8, experts_per_token=2):
        super().__init__()
        self.num_experts = num_experts
        self.experts_per_token = experts_per_token
        
        # 8个专家网络
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size * 4),
                nn.SiLU(),
                nn.Linear(hidden_size * 4, hidden_size)
            )
            for _ in range(num_experts)
        ])
        
        # 门控网络
        self.gate = nn.Linear(hidden_size, num_experts)
        
    def forward(self, x):
        # Top-2 routing
        gate_logits = self.gate(x)
        topk_weights, topk_indices = torch.topk(gate_logits, self.experts_per_token)
        topk_weights = F.softmax(topk_weights, dim=-1)
        
        # 稀疏激活
        output = torch.zeros_like(x)
        for expert_idx in range(self.num_experts):
            mask = (topk_indices == expert_idx).any(dim=-1)
            if mask.any():
                expert_output = self.experts[expert_idx](x[mask])
                output[mask] = expert_output * topk_weights[mask][:, expert_idx == topk_indices[mask]]
        
        return output
```

---

### 3.5 训练模块 (Step 5)

**文件**: `scripts/trainer.py`

#### 3.5.1 训练配置

```python
TRAINING_CONFIG = {
    'batch_size': 8,
    'gradient_accumulation_steps': 8,  # 论文: 8
    'learning_rate': 5e-4,              # 论文: 5e-4
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
    'warmup_steps': 1000,
    'total_steps': 175000,              # 论文: 175k steps
    'eval_steps': 5000,
    'save_steps': 10000,
    'context_length': 60,               # 60分钟
    'prediction_length': 90,            # 90分钟
    'max_seq_len': 2560
}
```

#### 3.5.2 训练流程

```
1. 加载tokenized数据
2. 按85%/15%划分训练/验证集
3. 创建attention mask (因果掩码)
4. 训练循环:
   - 前向传播
   - 计算cross-entropy loss
   - 反向传播 (梯度累积)
   - 更新参数
5. 定期评估 (Frechet distance)
6. 保存模型
```

---

### 3.6 预测模块 (Step 6-7)

**文件**: `scripts/predictor.py`

#### 3.6.1 自回归生成 (Step 6)

```python
@torch.no_grad()
def generate_trajectory(model, tokenizer, context_tokens, max_new_tokens=90):
    """
    自回归生成未来轨迹
    
    1. 将context tokens输入模型
    2. 采样下一个token
    3. 拼接回输入
    4. 重复直到生成足够token
    """
    model.eval()
    input_ids = torch.tensor([context_tokens])
    
    for _ in range(max_new_tokens):
        outputs = model(input_ids)
        next_token_logits = outputs['logits'][:, -1, :]
        
        # Temperature sampling
        next_token_logits = next_token_logits / temperature
        probs = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, 1)
        
        input_ids = torch.cat([input_ids, next_token], dim=-1)
    
    return input_ids[0].tolist()
```

#### 3.6.2 Token还原 (Step 7)

```python
def tokens_to_trajectory(token_ids, tokenizer):
    """
    将token序列还原为经纬度轨迹
    
    1. Token ID → pseudo-octal (反向映射)
    2. pseudo-octal → H3 int (解码)
    3. H3 int → H3 cell (h3.int_to_str)
    4. H3 cell → (lat, lon) (h3.cell_to_latlng)
    """
    trajectory = []
    for token_id in token_ids:
        lat, lon = tokenizer.decode(token_id)
        trajectory.append((lat, lon))
    return trajectory
```

---

### 3.7 评估模块 (Step 8)

**文件**: `src/mixtraj/evaluate.py`

#### 3.7.1 评估指标

```python
def evaluate_trajectory_prediction(predicted_trajectory, true_trajectory):
    """
    计算轨迹预测误差
    
    指标:
    1. Frechet Distance - 整体轨迹形状相似度
    2. Endpoint Error - 终点误差
    3. Mean Distance - 平均Haversine距离
    4. Median Distance - 中位数距离
    5. Relative Deviation - 相对偏差
    """
    frechet = frechet_distance(predicted_trajectory, true_trajectory)
    endpoint_error = haversine_distance(
        predicted_trajectory[-1], 
        true_trajectory[-1]
    )
    mean_dist = np.mean([
        haversine_distance(p, t) 
        for p, t in zip(predicted_trajectory, true_trajectory)
    ])
    
    return {
        'frechet_distance': frechet,
        'endpoint_error': endpoint_error,
        'mean_distance': mean_dist,
        'prediction_distance': haversine_distance(
            true_trajectory[0], true_trajectory[-1]
        )
    }
```

---

### 3.8 多采样Consensus (Step 9 - 可选)

**文件**: `scripts/predictor.py`

```python
def generate_with_consensus(model, tokenizer, context_tokens, n_samples=30):
    """
    多次采样生成多条轨迹，统计高重合度区域
    
    当85%-95%预测轨迹高度重合时，可认为模型较确定
    """
    all_trajectories = []
    
    for _ in range(n_samples):
        tokens = generate_trajectory(
            model, tokenizer, context_tokens, 
            temperature=0.8
        )
        trajectory = tokens_to_trajectory(tokens, tokenizer)
        all_trajectories.append(trajectory)
    
    # 统计每个时间步的token分布
    # 找出高重合度区域
    consensus_regions = find_consensus_regions(all_trajectories)
    
    return all_trajectories, consensus_regions
```

---

## 4. 完整流程脚本

**文件**: `scripts/main_pipeline.py`

```python
def main():
    """
    完整流程:
    1. 生成原始数据 (带异常)
    2. 数据清洗 (6步)
    3. Token化
    4. 模型训练
    5. 轨迹预测
    6. Token还原
    7. 评估
    """
    # Step 1: 生成原始数据
    print("Step 1: 生成原始数据...")
    raw_data = generate_synthetic_data()
    save_json(raw_data, 'data/raw/raw_trajectories.json')
    
    # Step 2: 数据清洗
    print("Step 2: 数据清洗...")
    cleaned_data = clean_trajectories(raw_data)
    save_json(cleaned_data, 'data/cleaned/cleaned_trajectories.json')
    
    # Step 3: Token化
    print("Step 3: Token化...")
    tokenizer = H3Tokenizer()
    tokenized_data = tokenize_trajectories(cleaned_data, tokenizer)
    save_json(tokenized_data, 'data/tokenized/tokenized_trajectories.json')
    
    # Step 4: 模型训练
    print("Step 4: 模型训练...")
    model = train_model(tokenized_data, tokenizer)
    torch.save(model.state_dict(), 'data/models/mixtraj_model.pt')
    
    # Step 5-6: 预测
    print("Step 5-6: 轨迹预测...")
    predictions = generate_predictions(model, tokenized_data, tokenizer)
    
    # Step 7: 还原
    print("Step 7: Token还原...")
    predicted_trajectories =还原_predictions(predictions, tokenizer)
    
    # Step 8: 评估
    print("Step 8: 评估...")
    metrics = evaluate_all(predicted_trajectories, tokenized_data)
    
    print(f"评估结果: {metrics}")
```

---

## 5. 数据目录结构

```
data/
├── raw/
│   ├── raw_trajectories.json      # 原始数据（含异常）
│   └── generation_stats.json     # 生成统计
│
├── cleaned/
│   ├── cleaned_trajectories.json  # 清洗后数据
│   └── cleaning_stats.json        # 清洗统计
│
├── tokenized/
│   ├── tokenized_trajectories.json  # Token化数据
│   └── vocabulary.json            # Pseudo-octal映射表
│
└── models/
    ├── mixtraj_model.pt           # 最终模型
    ├── mixtraj_train.pt           # 训练中的模型
    └── training_logs.json         # 训练日志
```

---

## 6. 实现顺序

### Phase 1: 数据处理 (Day 1)
1. ✅ 创建目录结构
2. 实现数据生成模块 (带异常注入)
3. 实现数据清洗模块 (6步)
4. 实现H3 Tokenizer (固定映射)
5. 实现Token还原 (Step 7)

### Phase 2: 模型训练 (Day 2)
6. 改进模型 (按论文参数)
7. 实现训练模块
8. 实现预测模块

### Phase 3: 集成测试 (Day 3)
9. 实现完整流程脚本
10. 生成论文-代码对照文档
11. 测试和调试

---

## 7. 预期结果

### 7.1 数据统计

| 阶段 | 数量 | 说明 |
|------|------|------|
| 原始轨迹 | 1000 | 含异常 |
| 清洗后 | ~800 | 去除异常 |
| Token数 | ~120,000 | 800 * 150 |
| 唯一Token | ~200 | 覆盖大部分词表 |

### 7.2 模型参数

| 参数 | 论文 | 实现 |
|------|------|------|
| 总参数量 | ~220M | ~220M |
| MoE稀疏度 | 75% | 75% |
| 激活专家数 | 2/8 | 2/8 |

### 7.3 评估指标

| 指标 | 预期值 |
|------|--------|
| Frechet Distance | 模拟数据中会较高（因模型未充分训练） |
| 轨迹形状 | 应能看到合理的船舶运动模式 |

---

## 8. 已知限制

1. **数据**: 使用合成数据，非真实AIS数据
2. **规模**: 训练数据量远小于论文 (论文约40亿tokens)
3. **硬件**: GPU训练需要CUDA支持
4. **评估**: 需要更多真实数据进行对比

---

## 9. 验证清单

- [ ] Step 1: 原始数据生成，包含4类异常
- [ ] Step 1: 6步清洗流程正确执行
- [ ] Step 2: H3 cell转换正确
- [ ] Step 3: Pseudo-octal映射表正确
- [ ] Step 4: 序列chunking正确
- [ ] Step 5: 模型训练收敛
- [ ] Step 6: 自回归生成正常
- [ ] Step 7: Token还原正确 (lat/lon)
- [ ] Step 8: Frechet distance计算正确
- [ ] Step 9: Consensus分析正确

---

**文档结束**
