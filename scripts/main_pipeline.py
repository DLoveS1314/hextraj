#!/usr/bin/env python
"""
完整流程脚本

论文 Step 1-9:
1. AIS 数据清洗
2. 经纬度 -> H3 cell
3. H3 -> pseudo-octal token
4. 序列切分
5. CLM 训练
6. CLM 推理
7. Token -> 经纬度
8. Frechet 评估
9. 多采样 (可选)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import subprocess
import time


def run_script(script_name, description):
    """
    运行一个脚本
    """
    print(f"\n{'='*60}")
    print(f"运行: {description}")
    print(f"{'='*60}\n")
    
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            check=True,
            cwd=os.path.dirname(__file__)
        )
        return True
    except Exception as e:
        print(f"    错误: {e}")
        return False


def main():
    print("=" * 60)
    print("MixTRAJ: 完整流程")
    print("=" * 60)
    print("\n此脚本将运行完整的论文流程 (Step 1-9)")
    
    # Step 1: 数据生成 (含异常)
    success = run_script(
        'generate_synthetic_data.py',
        "Step 1a: 生成带异常的模拟数据"
    )
    
    if not success:
        print("\n数据生成失败，跳过后续步骤")
        return
    
    # Step 1b: 数据清洗
    success = run_script(
        'data_cleaner.py',
        "Step 1b: 数据清洗 (6步)"
    )
    
    if not success:
        print("\n数据清洗失败")
        return
    
    # Step 2-4: Tokenization
    success = run_script(
        'tokenizer_pipeline.py',
        "Step 2-4: Tokenization (经纬度 -> H3 -> Token -> 切分)"
    )
    
    if not success:
        print("\nTokenization 失败")
        return
    
    # Step 5: 训练
    success = run_script(
        'trainer.py',
        "Step 5: 模型训练 (CLM)"
    )
    
    if not success:
        print("\n训练失败，尝试继续预测...")
    
    # Step 6-8: 预测 + 解码 + 评估
    success = run_script(
        'predictor.py',
        "Step 6-8: 预测 (自回归) + Token 还原 + Frechet 评估"
    )
    
    print("\n" + "=" * 60)
    print("完整流程结束!")
    print("=" * 60)
    print("\n生成的文件:")
    print("  - data/raw/raw_trajectories.json")
    print("  - data/cleaned/cleaned_trajectories.json")
    print("  - data/tokenized/tokenized_trajectories.json")
    print("  - data/models/mixtraj_final.pt")
    print("  - data/results/prediction_results.json")


if __name__ == '__main__':
    main()
