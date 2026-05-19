# MixTRAJ Web Application

基于 OpenLayers 的六角格轨迹预测可视化 Web 应用。

## 功能特性

- 🌍 **地图可视化**: 使用 OpenLayers 显示真实轨迹、预测轨迹和上下文轨迹
- 📊 **训练监控**: 使用 Chart.js 显示训练过程（loss、perplexity、学习率等）
- 🚀 **在线预测**: 支持从已有样本加载或在地图手绘轨迹进行预测
- 📁 **实验管理**: 加载和管理多个实验的结果

## 项目结构

```
webapp/
├── backend/
│   ├── __init__.py
│   ├── main.py           # FastAPI 后端入口
│   ├── data_service.py   # 数据读取服务
│   ├── model_manager.py  # 模型加载和推理
│   └── schemas.py        # Pydantic 数据模型
├── frontend/
│   ├── index.html        # 主页面
│   └── js/
│       ├── api.js        # API 客户端
│       ├── app.js        # 主应用逻辑
│       ├── charts.js     # 图表模块
│       └── map.js        # 地图模块
├── requirements.txt      # Python 依赖
└── start_server.py       # 启动脚本
```

## 快速开始

### 1. 安装依赖

在 `code/mixtraj-h3-maritime-forecasting/` 目录下：

```bash
cd webapp
pip install -r requirements.txt
```

### 2. 启动服务

```bash
python start_server.py
```

### 3. 打开浏览器

访问 http://localhost:8000

## 使用说明

### 查看已有样本

1. 选择一个实验
2. 在样本列表中点击任意样本
3. 在地图上查看：
   - 🔵 蓝色：上下文轨迹（输入）
   - 🔴 红色：预测轨迹
   - 🟢 绿色：真实轨迹

### 在线预测

#### 从样本预测

1. 选择 "From Sample" 模式
2. 选择一个样本
3. 设置要预测的 cell 数量
4. 点击 "Run Prediction"

#### 手绘轨迹预测

1. 选择 "Draw on Map" 模式
2. 在地图上点击绘制轨迹（双击结束）
3. 设置要预测的 cell 数量
4. 点击 "Run Prediction"

### 查看训练指标

点击 "Training Metrics" 标签页查看训练曲线。

## 技术栈

**后端**:
- FastAPI - Web 框架
- PyTorch - 深度学习
- H3 - 六角格索引

**前端**:
- OpenLayers - 地图库
- Chart.js - 图表库
- 原生 JavaScript - 无框架
