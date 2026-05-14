"""
测试环境配置
"""

import sys
print(f"Python 版本：{sys.version}")
print(f"Python 路径：{sys.executable}")
print(f"Python 安装路径：{sys.prefix}")

# 尝试导入关键库
try:
    import torch
    print(f"PyTorch 版本：{torch.__version__}")
except ImportError as e:
    print(f"PyTorch 导入失败：{e}")

try:
    import h3
    print(f"H3 库已安装")
except ImportError as e:
    print(f"H3 导入失败：{e}")

try:
    import numpy as np
    print(f"NumPy 版本：{np.__version__}")
except ImportError as e:
    print(f"NumPy 导入失败：{e}")
