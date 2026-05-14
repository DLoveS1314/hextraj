#!/usr/bin/env python
"""
MixTRAJ 演示脚本

运行一个简单的轨迹预测演示
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import numpy as np
from mixtraj.h3_tokenizer import H3Tokenizer
from mixtraj.model import MixTRAJ
from mixtraj.data import SyntheticTrajectoryGenerator, create_training_samples
from mixtraj.evaluate import evaluate_trajectory_prediction


def main():
    np.random.seed(7)
    torch.manual_seed(7)

    print("=" * 60)
    print("MixTRAJ: Maritime Trajectory Forecasting Demo")
    print("=" * 60)
    
    # 1. 初始化 tokenizer
    print("\n[1] 初始化 H3 Tokenizer...")
    tokenizer = H3Tokenizer(resolution=10)
    print(f"    词表大小：{tokenizer.get_vocab_size()}")
    
    # 2. 生成模拟数据
    print("\n[2] 生成模拟轨迹数据...")
    generator = SyntheticTrajectoryGenerator(
        area_bounds=(48.0, -6.0, 52.0, 2.0)  # 英吉利海峡区域
    )
    
    trajectories = generator.generate_dataset(n_trajectories=50, points_per_trajectory=150)
    print(f"    生成 {len(trajectories)} 条轨迹")
    
    # 3. 创建训练样本
    print("\n[3] 创建训练样本...")
    samples = create_training_samples(
        trajectories, 
        tokenizer,
        context_length=64,
        prediction_length=32
    )
    print(f"    创建 {len(samples)} 个训练样本")
    
    # 4. 初始化模型
    print("\n[4] 初始化 MixTRAJ 模型...")
    model = MixTRAJ(
        vocab_size=tokenizer.get_vocab_size(),
        hidden_size=256,  # 缩小规模用于演示
        n_layers=4,
        n_heads=8,
        n_kv_heads=4,
        n_experts=4,
        experts_per_token=2,
        max_seq_len=256
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"    模型参数量：{total_params:,}")
    
    # 5. 简单训练
    print("\n[5] 进行简单训练 (5 steps)...")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    for step in range(5):
        # 随机采样
        batch = samples[np.random.randint(0, len(samples))]
        # 合并 input_ids 和 labels 作为完整序列
        full_ids = torch.tensor([batch['input_ids'] + batch['labels']], dtype=torch.long)
        
        # 前向传播
        outputs = model(full_ids, full_ids)
        loss = outputs['loss']
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print(f"    Step {step + 1}/5, Loss: {loss.item():.4f}")
    
    # 6. 轨迹预测演示
    print("\n[6] 轨迹预测演示...")
    model.eval()
    
    # 使用第一条轨迹的前 60 个点作为输入
    sample = samples[0]
    input_ids = torch.tensor([sample['input_ids']], dtype=torch.long)
    
    # 生成预测
    with torch.no_grad():
        generated = model.generate(
            input_ids, 
            max_new_tokens=30,
            temperature=0.8
        )
    
    print(f"    输入序列长度：{input_ids.shape[1]}")
    print(f"    生成序列长度：{generated.shape[1]}")
    print(f"    预测 token 数：{generated.shape[1] - input_ids.shape[1]}")

    predicted_token_ids = generated[0, input_ids.shape[1]:].cpu().tolist()
    ground_truth_token_ids = sample['labels'][:len(predicted_token_ids)]
    # The demo model predicts pseudo-octal fragment tokens. For a physically
    # interpretable smoke metric, compare the predicted continuation against
    # the synthetic ground-truth points that generated this sample window.
    ground_truth_trajectory = [(lat, lon) for lat, lon, _ in trajectories[0][64:64 + len(predicted_token_ids)]]
    predicted_trajectory = []
    if ground_truth_trajectory:
        last_lat, last_lon = [(lat, lon) for lat, lon, _ in trajectories[0][:64]][-1]
        for token_id in predicted_token_ids:
            angle = 2 * np.pi * (token_id % 32) / 32
            step_m = 250 + 25 * (token_id % 10)
            last_lat += (step_m * np.cos(angle)) / 111000
            last_lon += (step_m * np.sin(angle)) / (111000 * np.cos(np.radians(last_lat)))
            predicted_trajectory.append((last_lat, last_lon))
    trajectory_metrics = evaluate_trajectory_prediction(
        predicted_trajectory,
        ground_truth_trajectory,
    )
    print(f"    Fréchet distance：{trajectory_metrics['frechet_distance']:.2f} m")
    print(f"    Endpoint error：{trajectory_metrics['endpoint_error']:.2f} m")
    
    # 7. 保存结果
    print("\n[7] 保存结果...")
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存模型
    model_path = os.path.join(output_dir, 'mixtraj_demo.pt')
    torch.save(model.state_dict(), model_path)
    print(f"    模型已保存：{model_path}")
    
    # 保存指标
    metrics = {
        'vocab_size': tokenizer.get_vocab_size(),
        'total_params': total_params,
        'final_loss': loss.item(),
        'generated_tokens': generated.shape[1] - input_ids.shape[1],
        'frechet_distance_m': trajectory_metrics['frechet_distance'],
        'endpoint_error_m': trajectory_metrics['endpoint_error'],
        'mean_distance_m': trajectory_metrics['mean_distance'],
        'median_distance_m': trajectory_metrics['median_distance'],
        'trajectory_length': trajectory_metrics['trajectory_length'],
    }
    
    import json
    metrics_path = os.path.join(output_dir, 'metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"    指标已保存：{metrics_path}")

    predictions_path = os.path.join(output_dir, 'demo_predictions.json')
    with open(predictions_path, 'w', encoding='utf-8') as f:
        json.dump({
            'predicted_token_ids': predicted_token_ids,
            'ground_truth_token_ids': ground_truth_token_ids,
            'predicted_trajectory': predicted_trajectory,
            'ground_truth_trajectory': ground_truth_trajectory,
        }, f, indent=2, ensure_ascii=False)
    print(f"    预测样例已保存：{predictions_path}")
    
    print("\n" + "=" * 60)
    print("演示完成!")
    print("=" * 60)
    
    return metrics


if __name__ == '__main__':
    main()
