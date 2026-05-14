#!/usr/bin/env python
"""
训练模块 (论文Step 5)

论文训练配置:
- batch_size: 实际论文可能更大，这里用小批
- gradient_accumulation_steps: 8
- learning_rate: 5e-4
- optimizer: AdamW
- scheduler: Cosine
- training_steps: 175k (实际论文)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional
from mixtraj.model import MixTRAJ
from mixtraj.h3_tokenizer import H3Tokenizer
from datetime import datetime
import random


class TrajectoryTrainingDataset(Dataset):
    """
    训练数据集
    """
    def __init__(self, tokenized_trajectories, context_length=60, prediction_length=90):
        self.samples = []
        self.context_length = context_length
        self.prediction_length = prediction_length
        
        for traj in tokenized_trajectories:
            token_ids = traj['token_ids']
            if len(token_ids) >= context_length + prediction_length:
                # 创建训练样本
                for i in range(len(token_ids) - context_length - prediction_length + 1):
                    context = token_ids[i:i+context_length]
                    target = token_ids[i+context_length:i+context_length+prediction_length]
                    self.samples.append({
                        'input_ids': torch.tensor(context, dtype=torch.long),
                        'labels': torch.tensor(target, dtype=torch.long)
                    })
        
        print(f"    创建 {len(self.samples)} 个训练样本")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    """
    批次整理函数
    """
    input_ids = torch.stack([item['input_ids'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    return {'input_ids': input_ids, 'labels': labels}


class Trainer:
    """
    训练器
    """
    def __init__(self, model, tokenizer, config):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, config['total_steps'])
        
        self.global_step = 0
        self.losses = []
        
    def train_epoch(self, dataloader):
        """
        训练一个 epoch
        """
        self.model.train()
        total_loss = 0
        
        for batch_idx, batch in enumerate(dataloader):
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # 前向传播
            outputs = self.model(input_ids, labels)
            loss = outputs['loss']
            
            # 梯度累积
            loss = loss / self.config['gradient_accumulation_steps']
            loss.backward()
            
            # 更新
            if (batch_idx + 1) % self.config['gradient_accumulation_steps'] == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['max_grad_norm'])
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                self.global_step += 1
                
                if self.global_step % self.config['log_steps'] == 0:
                    print(f"    Step {self.global_step}: Loss {loss.item():.4f}")
                    self.losses.append(loss.item())
            
            total_loss += loss.item()
            
        return total_loss / len(dataloader)
    
    def train(self, train_dataloader, val_dataloader=None):
        """
        完整训练流程
        """
        print(f"    使用设备: {self.device}")
        print(f"    模型参数量: {self.model.count_parameters():,}")
        
        best_loss = float('inf')
        
        for epoch in range(self.config['epochs']):
            print(f"\nEpoch {epoch+1}/{self.config['epochs']}")
            
            train_loss = self.train_epoch(train_dataloader)
            print(f"    平均 Loss: {train_loss:.4f}")
            
            # 保存
            if (epoch + 1) % self.config['save_epochs'] == 0:
                self.save_checkpoint()
        
        # 保存最终模型
        self.save_checkpoint()
        return self.model
    
    def save_checkpoint(self):
        """
        保存检查点
        """
        os.makedirs(self.config['output_dir'], exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_step': self.global_step,
            'config': self.config,
            'losses': self.losses
        }
        
        path = os.path.join(self.config['output_dir'], f'model_step_{self.global_step}.pt')
        torch.save(checkpoint, path)
        print(f"    模型已保存: {path}")


def main():
    print("=" * 60)
    print("MixTRAJ: 训练模块 (Step 5)")
    print("=" * 60)
    
    # 1. 加载 Tokenized 数据
    print("\n[1] 加载 Tokenized 数据...")
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'tokenized')
    data_file = os.path.join(data_dir, 'tokenized_trajectories.json')
    
    if not os.path.exists(data_file):
        print(f"错误: 文件不存在 {data_file}")
        print("请先运行: python scripts/tokenizer_pipeline.py")
        return
    
    with open(data_file, 'r', encoding='utf-8') as f:
        tokenized_data = json.load(f)
    
    # 2. 初始化模型和 Tokenizer
    print("\n[2] 初始化模型...")
    tokenizer = H3Tokenizer(resolution=10, vocab_size=270)
    
    config = {
        'vocab_size': 270,
        'hidden_size': 1024,
        'n_layers': 10,
        'n_heads': 16,
        'n_kv_heads': 8,
        'n_experts': 8,
        'experts_per_token': 2,
        'sliding_window': 256,
        'max_seq_len': 2560,
        'batch_size': 4,
        'epochs': 5,
        'learning_rate': 5e-4,
        'weight_decay': 0.01,
        'max_grad_norm': 1.0,
        'gradient_accumulation_steps': 8,
        'total_steps': 1000,  # 演示用，论文175k
        'log_steps': 10,
        'save_epochs': 1,
        'context_length': 60,
        'prediction_length': 90,
        'output_dir': os.path.join(os.path.dirname(__file__), '..', 'data', 'models')
    }
    
    model = MixTRAJ(**config)
    
    # 3. 创建数据集
    print("\n[3] 创建训练数据集...")
    dataset = TrajectoryTrainingDataset(
        tokenized_data['trajectories'],
        config['context_length'],
        config['prediction_length']
    )
    
    # 小批量演示
    small_dataset = torch.utils.data.Subset(dataset, list(range(min(50, len(dataset)))))
    dataloader = DataLoader(small_dataset, batch_size=config['batch_size'], shuffle=True, collate_fn=collate_fn)
    
    # 4. 训练
    print("\n[4] 开始训练...")
    trainer = Trainer(model, tokenizer, config)
    trained_model = trainer.train(dataloader)
    
    # 5. 保存
    final_path = os.path.join(config['output_dir'], 'mixtraj_final.pt')
    torch.save(trained_model.state_dict(), final_path)
    print(f"    最终模型已保存: {final_path}")
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
