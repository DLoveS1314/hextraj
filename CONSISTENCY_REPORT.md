# MixTRAJ 代码与论文一致性对比

## 论文核心流程

根据论文阅读报告，MixTRAJ 的完整流程分为9个步骤：

```
Step 1: AIS数据清洗 (非代码重点)
Step 2: 经纬度 → H3 cell (resolution 10)
Step 3: H3 cell → pseudo-octal token (270词表) ⚠️ 部分不一致
Step 4: 序列chunking (2560 token max)
Step 5: CLM训练
Step 6: CLM推理 (自回归生成) ✅ 一致
Step 7: Token → H3 cell → 经纬度 ❌ 完全缺失
Step 8: Frechet distance评估 ✅ 一致
Step 9: 多采样consensus (可选)
```

## 一致性分析

### ✅ 完全一致的模块

1. **H3 Tokenization (Step 2)**
   - 论文：使用 `h3.latlng_to_cell(lat, lng, res=10)`
   - 代码：✅ 完全一致

2. **自回归生成 (Step 6)**
   - 论文：以 context 为前缀，逐个自回归生成后续 token
   - 代码：✅ 完全一致（使用 top-k 采样）

3. **评估指标 (Step 8)**
   - 论文：Frechet distance + Haversine distance
   - 代码：✅ 完全一致（evaluate.py）

### ⚠️ 部分不一致的模块

1. **Pseudo-octal Tokenization (Step 3)**

   **论文实现：**
   ```
   H3 cell (64-bit) 
   → 丢弃前12 bits
   → Base cell: 2字符hex
   → 每层resolution: 1位octal digit
   → 映射到270 token词表（固定映射表）
   ```

   **代码实现：**
   ```python
   # h3_to_pseudo_octal() 正确提取了base cell和octal digit
   base_cell = (h3_int >> 52) & 0xFF
   octal_digit = (h3_int >> (48 - i * 4)) & 0x07
   
   # 但使用hash映射到vocab，而非固定映射表
   token_id = hash(tuple(tokens)) % 270
   ```

   **影响：** 简化实现可能导致：
   - 不同H3 cell可能映射到相同token
   - 模型学到的空间关系可能不够精确

2. **MoE Layer**

   **论文实现：**
   - 8 experts
   - Top-2 routing (每个token激活2个expert)
   - 使用门控网络加权

   **代码实现：**
   ```python
   # 简化为所有experts平均输出
   outputs = []
   for expert in self.experts:
       outputs.append(expert(x))
   output = sum(outputs) / len(outputs)
   ```

   **影响：** 
   - 模型参数量约为论文的1/4（因为不是稀疏激活）
   - 推理速度可能更慢

### ❌ 完全缺失的模块

1. **Token还原为经纬度 (Step 7)**

   **论文实现：**
   ```
   预测的token序列
   → pseudo-octal解码
   → H3 64-bit id
   → h3.cell_to_latlng(cell) 获取centroid
   → 还原为经纬度轨迹
   ```

   **代码状态：** ❌ 完全缺失

   **需要实现：**
   - `pseudo_octal_to_h3_int()`: pseudo-octal → H3 64-bit id
   - `token_to_latlng()`: token ID → 经纬度
   - `tokens_to_trajectory()`: token序列 → 轨迹坐标

## 修复建议

### 高优先级（必须修复）

1. **添加Step 7的完整实现**
   - 实现pseudo-octal解码为H3 cell
   - 添加`h3.cell_to_latlng()`调用
   - 在demo中添加轨迹还原和可视化

### 中优先级（建议修复）

2. **改进Token映射**
   - 使用固定的pseudo-octal → 270 token映射表
   - 参考论文的映射逻辑实现

3. **恢复真实MoE**
   - 实现top-k routing
   - 添加门控网络

### 低优先级（可选）

4. **添加Step 9 (多采样consensus)**
   - 多次采样生成多条预测
   - 统计高重合度

## 当前模型参数对比

| 配置 | 论文 | 代码 | 说明 |
|------|------|------|------|
| vocab_size | 270 | 270 | ✅ 一致 |
| hidden_size | 1024 | 256 | ⚠️ 缩小用于演示 |
| n_layers | 10 | 4 | ⚠️ 缩小用于演示 |
| n_heads | 16 | 8 | ⚠️ 缩小用于演示 |
| n_kv_heads | 8 | 4 | ⚠️ 缩小用于演示 |
| n_experts | 8 | 4 | ⚠️ 缩小用于演示 |
| experts_per_token | 2 | N/A | ❌ 简化为平均 |
| sliding_window | 256 | N/A | ⚠️ 未实现 |
| max_seq_len | 2560 | 256 | ⚠️ 缩小用于演示 |
| 总参数量 | ~220M | 9.3M | - |

## 总结

当前代码的核心逻辑（自回归生成 + H3 tokenization + 评估）与论文一致，但存在两个关键差异：

1. **缺少Step 7**：无法将预测的token还原为经纬度轨迹
2. **MoE简化**：使用平均输出而非稀疏激活

这两个差异都会影响模型的实际使用。建议优先添加Step 7的完整实现。
