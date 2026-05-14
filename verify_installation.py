
import sys
import torch
import numpy as np
import h3
import transformers
import tqdm

print("=" * 60)
print("环境验证")
print("=" * 60)
print(f"Python 版本: {sys.version}")
print(f"NumPy 版本: {np.__version__}")
print(f"H3 版本: {h3.__version__}")
print(f"Transformers 版本: {transformers.__version__}")
print(f"PyTorch 版本: {torch.__version__}")
print(f"PyTorch CUDA 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"PyTorch CUDA 版本: {torch.version.cuda}")
    print(f"PyTorch CUDA 设备数量: {torch.cuda.device_count()}")
    print(f"PyTorch 当前 CUDA 设备: {torch.cuda.current_device()}")
    print(f"PyTorch CUDA 设备名称: {torch.cuda.get_device_name(torch.cuda.current_device())}")
print(f"TQDM 版本: {tqdm.__version__}")
print("=" * 60)
print("测试 H3 功能")
print("=" * 60)
# 测试 H3 索引
lat, lng = 39.9042, 116.4074  # 北京
h3_cell = h3.latlng_to_cell(lat, lng, 10)
print(f"坐标 ({lat}, {lng}) 在分辨率 10 下的 H3 索引: {h3_cell}")
print(f"H3 索引的边界: {h3.cell_to_boundary(h3_cell)}")
print("=" * 60)
print("测试 PyTorch 基础功能")
print("=" * 60)
x = torch.tensor([1.0, 2.0, 3.0])
print(f"PyTorch 张量: {x}")
if torch.cuda.is_available():
    x_gpu = x.to('cuda')
    print(f"PyTorch GPU 张量: {x_gpu}")
print("=" * 60)
print("环境验证完成！")
print("=" * 60)

