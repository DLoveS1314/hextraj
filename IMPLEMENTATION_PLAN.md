# MixTRAJ 实现计划

**日期**: 2026-05-13  
**状态**: 执行中

---

## 实现顺序

### Phase 1: 数据处理

#### Task 1.1: 实现数据生成模块 (带异常注入)
**文件**: `scripts/generate_synthetic_data.py`  
**状态**: 待实现  
**依赖**: 无

**实现内容**:
- 生成基础轨迹（英吉利海峡区域）
- 注入4类异常：
  - Teleportation (5%)
  - Erratic Jumps (10%)
  - Duplicates (8%)
  - Zero Speed (15%)
- 保存为JSON格式

**验证方法**:
- 运行脚本生成100条轨迹
- 检查JSON格式正确
- 确认4类异常都有出现

---

#### Task 1.2: 实现数据清洗工具函数
**文件**: `src/mixtraj/cleaner.py`  
**状态**: 待实现  
**依赖**: Task 1.1

**实现内容**:
- DBSCAN聚类函数
- 速度计算函数
- 重复检测函数
- 轨迹过滤函数

---

#### Task 1.3: 实现数据清洗主流程
**文件**: `scripts/data_cleaner.py`  
**状态**: 待实现  
**依赖**: Task 1.2

**实现内容**:
- Step 1: Level-1 DBSCAN (epsilon=10)
- Step 2: 删除重复时间戳
- Step 3: 删除SOG=0点
- Step 4: Level-2 DBSCAN (epsilon=0.1)
- Step 5: 过滤centroid<15m clusters
- Step 6: 速度>100km/h过滤

**验证方法**:
- 运行清洗流程
- 检查清洗统计正确
- 确认异常被正确去除

---

### Phase 2: Tokenization

#### Task 2.1: 实现固定Pseudo-octal映射
**文件**: `src/mixtraj/h3_tokenizer.py`  
**状态**: 待实现  
**依赖**: 无

**实现内容**:
- 创建pseudo-octal到token的映射表
- 实现encode()函数
- 实现decode()函数 (Step 7)

**验证方法**:
- 测试encode/decode对称性
- 验证270词表

---

#### Task 2.2: 实现Token化流程
**文件**: `scripts/tokenizer_pipeline.py`  
**状态**: 待实现  
**依赖**: Task 2.1

**实现内容**:
- 读取清洗后数据
- Token化所有轨迹
- 保存tokenized数据

---

### Phase 3: 模型

#### Task 3.1: 改进模型 (按论文参数)
**文件**: `src/mixtraj/model.py`  
**状态**: 待实现  
**依赖**: 无

**实现内容**:
- 参数量恢复到论文规模 (hidden=1024, layers=10)
- 实现真实的MoE top-2 routing
- 添加RoPE位置编码

**验证方法**:
- 参数量约220M
- MoE正确路由

---

#### Task 3.2: 实现训练模块
**文件**: `scripts/trainer.py`  
**状态**: 待实现  
**依赖**: Task 3.1

**实现内容**:
- 数据加载器
- 训练循环
- 梯度累积
- 学习率调度

---

#### Task 3.3: 实现预测模块
**文件**: `scripts/predictor.py`  
**状态**: 待实现  
**依赖**: Task 3.1, Task 2.1

**实现内容**:
- 自回归生成
- Token还原为轨迹
- Frechet评估

---

### Phase 4: 集成

#### Task 4.1: 实现完整流程脚本
**文件**: `scripts/main_pipeline.py`  
**状态**: 待实现  
**依赖**: Task 1.3, Task 2.2, Task 3.2, Task 3.3

**实现内容**:
- 串联所有流程
- 生成最终报告

---

#### Task 4.2: 生成论文-代码对照文档
**文件**: `PAPER_CODE_MAPPING.md`  
**状态**: 待实现  
**依赖**: 全部Task完成

**实现内容**:
- Step 1-9对应的代码位置
- 缺失功能的标注

---

## 每日目标

**Day 1**: 完成Phase 1 (数据处理)
**Day 2**: 完成Phase 2 (Tokenization) + Phase 3 (模型)
**Day 3**: 完成Phase 4 (集成) + 文档

---

## 验证清单

- [ ] Task 1.1: 数据生成正常
- [ ] Task 1.2: 清洗工具函数正确
- [ ] Task 1.3: 清洗流程正确
- [ ] Task 2.1: Token映射正确
- [ ] Task 2.2: Token化正常
- [ ] Task 3.1: 模型参数正确
- [ ] Task 3.2: 训练收敛
- [ ] Task 3.3: 预测正常
- [ ] Task 4.1: 完整流程运行
- [ ] Task 4.2: 文档完整

---

**计划结束**
