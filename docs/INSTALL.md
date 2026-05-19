# MixTRAJ 安装与运行指南

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- h3 库
- NumPy

## 安装步骤

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

如果 `pip` 不可用，请手动安装：

```bash
pip install torch h3 numpy transformers tqdm
```

### 2. 验证安装

运行测试脚本：

```bash
python test_env.py
```

### 3. 运行演示

```bash
python scripts/run_demo.py
```

### 4. 生成模拟数据

```bash
python scripts/generate_synthetic_data.py
```

## 常见问题

### Python 未找到

如果系统提示 "python 不是可识别的命令"，请：

1. 检查 Python 是否已安装
2. 将 Python 添加到系统 PATH 环境变量
3. 或使用完整路径运行，例如：
   ```
   C:\Python311\python.exe scripts/run_demo.py
   ```

### h3 库安装失败

h3 库可能需要编译，请确保已安装 Visual C++ Build Tools。

或者使用预编译版本：

```bash
pip install h3 --only-binary :all:
```

## 项目结构

```
mixtraj-h3-maritime-forecasting/
├── src/mixtraj/              # 核心模块
│   ├── h3_tokenizer.py       # H3 编码
│   ├── model.py              # MixTRAJ 模型
│   ├── data.py               # 数据生成
│   └── evaluate.py           # 评估指标
├── scripts/                  # 运行脚本
├── data/synthetic/           # 模拟数据
├── outputs/                  # 输出结果
└── requirements.txt          # 依赖
```

## 代码示例

```python
from mixtraj.h3_tokenizer import H3Tokenizer
from mixtraj.model import MixTRAJ

# 初始化 tokenizer
tokenizer = H3Tokenizer(resolution=10)

# 经纬度转 token
token = tokenizer.latlng_to_token(50.0, -2.0)
print(f"Token: {token}")

# 初始化模型
model = MixTRAJ(vocab_size=270, hidden_size=256, n_layers=4)
print(f"模型参数量：{sum(p.numel() for p in model.parameters()):,}")
```
