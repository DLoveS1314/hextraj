#!/usr/bin/env python
"""
预测模块 (论文Step 6-7-8)

Step 6: CLM 推理 (自回归生成)
Step 7: Token 还原为经纬度
Step 8: Frechet Distance 评估
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import json
import torch
import numpy as np
from typing import Dict, List, Tuple
from mixtraj.model import MixTRAJ
from mixtraj.h3_tokenizer import H3Tokenizer
from mixtraj.evaluate import (
    haversine_distance,
    frechet_distance,
    evaluate_trajectory_prediction
)


class Predictor:
    """
    预测器
    """
    def __init__(self, model, tokenizer, device=None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
    
    def predict(self, context_token_ids, max_new_tokens=90, temperature=1.0, top_k=50):
        """
        预测轨迹
        """
        with torch.no_grad():
            input_ids = torch.tensor([context_token_ids], dtype=torch.long).to(self.device)
            
            generated = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k
            )
            
            # 返回预测部分
            predicted_token_ids = generated[0, len(context_token_ids):].tolist()
            return predicted_token_ids
    
    def predict_and_decode(self, context_tokens, max_new_tokens=90):
        """
        预测并解码为经纬度轨迹
        """
        # 预测
        predicted_tokens = self.predict(context_tokens, max_new_tokens)
        
        # Step 7: 解码为经纬度
        predicted_trajectory = self.tokenizer.decode_trajectory(predicted_tokens)
        
        return predicted_trajectory, predicted_tokens


def main():
    print("=" * 60)
    print("MixTRAJ: 预测模块 (Step 6-7-8)")
    print("=" * 60)
    
    # 1. 加载数据和模型
    print("\n[1] 加载数据和模型...")
    
    # 数据
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'tokenized')
    data_file = os.path.join(data_dir, 'tokenized_trajectories.json')
    
    if not os.path.exists(data_file):
        print(f"错误: 文件不存在 {data_file}")
        return
    
    with open(data_file, 'r', encoding='utf-8') as f:
        tokenized_data = json.load(f)
    
    # 模型
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'models')
    model_path = os.path.join(model_dir, 'mixtraj_final.pt')
    
    tokenizer = H3Tokenizer()
    
    config = {
        'vocab_size': 270,
        'hidden_size': 1024,
        'n_layers': 10,
        'n_heads': 16,
        'n_kv_heads': 8,
        'n_experts': 8,
        'experts_per_token': 2,
        'sliding_window': 256,
        'max_seq_len': 2560
    }
    
    model = MixTRAJ(**config)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        print("    模型已加载")
    else:
        print("    使用随机初始化模型 (演示用)")
    
    # 2. 准备样本
    print("\n[2] 准备预测样本...")
    
    if len(tokenized_data['trajectories']) == 0:
        print("    没有可用轨迹")
        return
    
    traj = tokenized_data['trajectories'][0]
    token_ids = traj['token_ids']
    
    context_length = 60
    prediction_length = 90
    
    if len(token_ids) < context_length + prediction_length:
        print("    轨迹太短")
        return
    
    context_tokens = token_ids[:context_length]
    true_tokens = token_ids[context_length:context_length+prediction_length]
    
    print(f"    Context长度: {len(context_tokens)}")
    print(f"    Prediction长度: {len(true_tokens)}")
    
    # 3. 预测
    print("\n[3] 开始预测...")
    
    predictor = Predictor(model, tokenizer)
    
    # 解码真实轨迹
    true_trajectory = tokenizer.decode_trajectory(true_tokens)
    
    # 预测
    predicted_trajectory, predicted_tokens = predictor.predict_and_decode(
        context_tokens,
        max_new_tokens=prediction_length
    )
    
    print(f"    生成了 {len(predicted_trajectory)} 个点")
    
    # 4. 评估
    print("\n[4] 评估 (Step 8)...")
    
    metrics = evaluate_trajectory_prediction(predicted_trajectory, true_trajectory)
    
    print(f"    Frechet Distance: {metrics['frechet_distance']:.2f} meters")
    print(f"    Endpoint Error: {metrics['endpoint_error']:.2f} meters")
    print(f"    Mean Distance: {metrics['mean_distance']:.2f} meters")
    
    # 5. 保存结果
    print("\n[5] 保存结果...")
    
    results = {
        'context_tokens': context_tokens,
        'true_tokens': true_tokens,
        'predicted_tokens': predicted_tokens,
        'true_trajectory': true_trajectory,
        'predicted_trajectory': predicted_trajectory,
        'metrics': metrics
    }
    
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'results')
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, 'prediction_results.json')
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print(f"    结果已保存: {output_file}")
    
    print("\n" + "=" * 60)
    print("预测完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
