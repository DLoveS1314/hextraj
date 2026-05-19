#!/usr/bin/env python
"""
Tokenization Pipeline

论文Step 2-4: 
1. 经纬度 -> H3 cell
2. H3 -> pseudo-octal token
3. 序列切分

使用方法:
    python scripts/tokenizer_pipeline.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import json
from typing import Dict, List, Tuple
from mixtraj.h3_tokenizer import H3Tokenizer
from datetime import datetime


class TokenizationPipeline:
    """
    Tokenization 管道
    
    实现论文Step 2-4
    """
    
    def __init__(self, 
                 resolution: int = 10, 
                 vocab_size: int = 270,
                 max_length: int = 2560):
        """
        参数:
            resolution: H3 resolution
            vocab_size: 词表大小
            max_length: 最大序列长度
        """
        self.tokenizer = H3Tokenizer(resolution=resolution, vocab_size=vocab_size)
        self.max_length = max_length
        
        # 统计
        self.stats = {
            'n_trajectories': 0,
            'total_tokens': 0,
            'unique_tokens': set(),
            'token_counts': {},
            'chunk_stats': []
        }
    
    def tokenize_dataset(self, dataset: Dict) -> Dict:
        """
        Tokenize 整个数据集
        
        参数:
            dataset: 清洗后的数据集
            
        返回:
            Tokenized 数据集
        """
        tokenized_trajectories = []
        
        for i, traj in enumerate(dataset['trajectories']):
            try:
                # 提取经纬度
                points = traj['points']
                trajectory = [(p['lat'], p['lon']) for p in points]
                
                # Tokenize
                token_ids = self.tokenizer.encode_trajectory(trajectory)
                
                # 更新统计
                for token_id in token_ids:
                    self.stats['unique_tokens'].add(token_id)
                    self.stats['token_counts'][token_id] = \
                        self.stats['token_counts'].get(token_id, 0) + 1
                
                # 切分
                chunks = self.tokenizer.chunk_sequence(
                    token_ids, 
                    max_length=self.max_length
                )
                
                # 保存
                tokenized_trajectories.append({
                    'mmsi': traj['mmsi'],
                    'vessel_type': traj.get('vessel_type', 'unknown'),
                    'token_ids': token_ids,
                    'chunks': chunks,
                    'n_tokens': len(token_ids),
                    'n_chunks': len(chunks)
                })
                
                self.stats['n_trajectories'] += 1
                self.stats['total_tokens'] += len(token_ids)
                
            except Exception as e:
                print(f"    轨迹 {i} Tokenization 错误: {str(e)}")
            
            if (i + 1) % 100 == 0:
                print(f"    已处理 {i + 1}/{len(dataset['trajectories'])} 条轨迹")
        
        # 构建最终结果
        tokenized_dataset = {
            'metadata': {
                'n_trajectories': self.stats['n_trajectories'],
                'total_tokens': self.stats['total_tokens'],
                'unique_tokens': len(self.stats['unique_tokens']),
                'resolution': self.tokenizer.resolution,
                'vocab_size': self.tokenizer.vocab_size,
                'max_length': self.max_length,
                'tokenization_time': datetime.now().isoformat(),
                'source_metadata': dataset.get('metadata', {})
            },
            'token_stats': self._calculate_token_stats(),
            'trajectories': tokenized_trajectories
        }
        
        return tokenized_dataset
    
    def _calculate_token_stats(self) -> Dict:
        """计算token统计"""
        total_unique = len(self.stats['unique_tokens'])
        vocab_coverage = total_unique / self.tokenizer.vocab_size
        
        return {
            'total_unique_tokens': total_unique,
            'vocab_size': self.tokenizer.vocab_size,
            'vocab_coverage': vocab_coverage,
            'token_frequencies': dict(sorted(
                self.stats['token_counts'].items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:20])  # 前20个最常用的token
        }
    
    def print_summary(self):
        """打印摘要"""
        print("\n" + "=" * 60)
        print("Tokenization 摘要")
        print("=" * 60)
        
        print(f"\n轨迹数量: {self.stats['n_trajectories']}")
        print(f"总token数: {self.stats['total_tokens']:,}")
        print(f"唯一token数: {len(self.stats['unique_tokens'])}")
        print(f"词表覆盖率: {len(self.stats['unique_tokens']) / self.tokenizer.vocab_size:.1%}")
        
        print(f"\nTop 5 最常用token:")
        sorted_counts = sorted(
            self.stats['token_counts'].items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:5]
        for token_id, count in sorted_counts:
            print(f"  Token {token_id}: {count:,} ({count/self.stats['total_tokens']:.1%})")
        
        print("=" * 60)


def main():
    print("=" * 60)
    print("MixTRAJ: Tokenization Pipeline (Step 2-4)")
    print("=" * 60)
    
    # 1. 加载清洗后的数据
    print("\n[1] 加载清洗后的数据...")
    input_dir = os.path.join(
        os.path.dirname(__file__), 
        '..', 
        'data', 
        'cleaned'
    )
    input_file = os.path.join(input_dir, 'cleaned_trajectories.json')
    
    if not os.path.exists(input_file):
        print(f"错误: 文件不存在 {input_file}")
        print("请先运行: python scripts/data_cleaner.py")
        return
    
    with open(input_file, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    print(f"    加载 {len(dataset['trajectories'])} 条轨迹")
    
    # 2. 初始化 Pipeline
    print("\n[2] 初始化 Tokenizer...")
    pipeline = TokenizationPipeline(
        resolution=10,
        vocab_size=270,
        max_length=2560
    )
    print("    参数:")
    print(f"      H3 resolution: {pipeline.tokenizer.resolution}")
    print(f"      词表大小: {pipeline.tokenizer.vocab_size}")
    print(f"      最大序列长度: {pipeline.max_length}")
    
    # 3. 执行 Tokenization
    print("\n[3] 执行 Tokenization...")
    tokenized_dataset = pipeline.tokenize_dataset(dataset)
    
    # 4. 打印摘要
    pipeline.print_summary()
    
    # 5. 保存 Tokenized 数据
    print("\n[4] 保存 Tokenized 数据...")
    output_dir = os.path.join(
        os.path.dirname(__file__), 
        '..', 
        'data', 
        'tokenized'
    )
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, 'tokenized_trajectories.json')
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(tokenized_dataset, f, indent=2, ensure_ascii=False)
    
    print(f"    数据已保存: {output_file}")
    
    # 6. 保存词表映射（可选）
    vocab_file = os.path.join(output_dir, 'vocabulary.json')
    vocab_data = {
        'pseudo_octal_to_token': dict(pipeline.tokenizer.pseudo_octal_to_token),
        'token_to_pseudo_octal': dict(pipeline.tokenizer.token_to_pseudo_octal)
    }
    
    with open(vocab_file, 'w', encoding='utf-8') as f:
        json.dump(vocab_data, f, indent=2, ensure_ascii=False)
    
    print(f"    词表已保存: {vocab_file}")
    
    print("\n" + "=" * 60)
    print("Tokenization 完成!")
    print("=" * 60)
    print(f"\n下一步: 模型训练")
    print(f"  python scripts/run_training.py")


if __name__ == '__main__':
    main()
