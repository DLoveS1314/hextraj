#!/usr/bin/env python
"""
数据清洗主流程

论文Step 1: AIS数据清洗 - 6步清洗流程

清洗流程:
1. Level-1 DBSCAN (epsilon=10) - 过滤全局离群点
2. 删除重复时间戳
3. 删除SOG=0的静止点
4. Level-2 DBSCAN (epsilon=0.1) - 过滤GNSS抖动
5. 过滤centroid距离<15m的cluster
6. 速度>100km/h视为teleportation并丢弃

使用方法:
    python scripts/data_cleaner.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import json
from typing import Dict, List
from mixtraj.cleaner import clean_single_trajectory
from datetime import datetime


class AISTrajectoryCleaner:
    """
    AIS轨迹数据清洗器
    
    实现论文6步清洗流程
    """
    
    def __init__(self, 
                 level1_eps: float = 10.0,
                 level2_eps: float = 0.1,
                 max_speed: float = 100.0,
                 min_cluster_distance: float = 15.0):
        """
        参数:
            level1_eps: Level 1 DBSCAN epsilon
            level2_eps: Level 2 DBSCAN epsilon
            max_speed: 最大允许速度(km/h)
            min_cluster_distance: 最小簇距离(米)
        """
        self.level1_eps = level1_eps
        self.level2_eps = level2_eps
        self.max_speed = max_speed
        self.min_cluster_distance = min_cluster_distance
        
        # 清洗统计
        self.stats = {
            'original_trajectories': 0,
            'cleaned_trajectories': 0,
            'trajectories_with_errors': 0,
            'total_original_points': 0,
            'total_cleaned_points': 0,
            'step_stats': {
                'step1_removed': 0,
                'step2_removed': 0,
                'step3_removed': 0,
                'step4_removed': 0,
                'step5_removed': 0
            },
            'trajectory_stats': []
        }
    
    def clean_dataset(self, dataset: Dict) -> Dict:
        """
        清洗整个数据集
        
        参数:
            dataset: 原始数据集
            
        返回:
            清洗后的数据集
        """
        self.stats['original_trajectories'] = len(dataset['trajectories'])
        
        cleaned_trajectories = []
        
        for i, traj in enumerate(dataset['trajectories']):
            try:
                # 清洗单条轨迹
                cleaned_traj, traj_stats = clean_single_trajectory(
                    traj,
                    level1_eps=self.level1_eps,
                    level2_eps=self.level2_eps,
                    max_speed=self.max_speed,
                    min_cluster_distance=self.min_cluster_distance
                )
                
                # 只有保留点数量>5的轨迹才保存
                if len(cleaned_traj['points']) >= 5:
                    cleaned_trajectories.append(cleaned_traj)
                    self.stats['cleaned_trajectories'] += 1
                
                # 更新统计
                self.stats['total_original_points'] += traj_stats['original_points']
                self.stats['total_cleaned_points'] += traj_stats['final_points']
                for key in ['step1_removed', 'step2_removed', 'step3_removed', 
                           'step4_removed', 'step5_removed']:
                    self.stats['step_stats'][key] += traj_stats[key]
                
                # 保存单条轨迹统计
                self.stats['trajectory_stats'].append({
                    'mmsi': traj['mmsi'],
                    'original_points': traj_stats['original_points'],
                    'final_points': traj_stats['final_points']
                })
                
            except Exception as e:
                print(f"    轨迹 {i} ({traj['mmsi']}) 清洗错误: {str(e)}")
                self.stats['trajectories_with_errors'] += 1
            
            if (i + 1) % 100 == 0:
                print(f"    已清洗 {i + 1}/{self.stats['original_trajectories']} 条轨迹")
        
        # 构建清洗后的数据集
        cleaned_dataset = {
            'metadata': {
                'original_n_trajectories': self.stats['original_trajectories'],
                'n_trajectories': self.stats['cleaned_trajectories'],
                'level1_eps': self.level1_eps,
                'level2_eps': self.level2_eps,
                'max_speed': self.max_speed,
                'min_cluster_distance': self.min_cluster_distance,
                'cleaning_time': datetime.now().isoformat(),
                'source_metadata': dataset.get('metadata', {})
            },
            'cleaning_stats': self._calculate_retention_stats(),
            'trajectories': cleaned_trajectories
        }
        
        return cleaned_dataset
    
    def _calculate_retention_stats(self) -> Dict:
        """计算保留率统计"""
        total_points_removed = sum(self.stats['step_stats'].values())
        
        retention_rate = 0.0
        if self.stats['total_original_points'] > 0:
            retention_rate = self.stats['total_cleaned_points'] / self.stats['total_original_points']
        
        return {
            'removed_by_level1_dbscan': self.stats['step_stats']['step1_removed'],
            'removed_duplicates': self.stats['step_stats']['step2_removed'],
            'removed_zero_speed': self.stats['step_stats']['step3_removed'],
            'removed_erratic': self.stats['step_stats']['step4_removed'],
            'removed_teleportation': self.stats['step_stats']['step5_removed'],
            'total_removed': total_points_removed,
            'total_original_points': self.stats['total_original_points'],
            'total_cleaned_points': self.stats['total_cleaned_points'],
            'point_retention_rate': retention_rate,
            'trajectory_retention_rate': self.stats['cleaned_trajectories'] / self.stats['original_trajectories'] if self.stats['original_trajectories'] > 0 else 0.0
        }
    
    def print_summary(self):
        """打印清洗摘要"""
        print("\n" + "=" * 60)
        print("数据清洗摘要")
        print("=" * 60)
        
        print(f"\n原始轨迹: {self.stats['original_trajectories']}")
        print(f"保留轨迹: {self.stats['cleaned_trajectories']}")
        print(f"清洗错误: {self.stats['trajectories_with_errors']}")
        
        print(f"\n原始点数量: {self.stats['total_original_points']:,}")
        print(f"保留点数量: {self.stats['total_cleaned_points']:,}")
        
        stats = self._calculate_retention_stats()
        
        print(f"\n各步骤移除:")
        print(f"  Step 1 (DBSCAN): {stats['removed_by_level1_dbscan']:,}")
        print(f"  Step 2 (重复): {stats['removed_duplicates']:,}")
        print(f"  Step 3 (零速度): {stats['removed_zero_speed']:,}")
        print(f"  Step 4 (抖动): {stats['removed_erratic']:,}")
        print(f"  Step 5-6 (高速): {stats['removed_teleportation']:,}")
        
        print(f"\n点保留率: {stats['point_retention_rate']:.1%}")
        print(f"轨迹保留率: {stats['trajectory_retention_rate']:.1%}")
        print("=" * 60)


def main():
    print("=" * 60)
    print("MixTRAJ: AIS数据清洗 (6步流程)")
    print("=" * 60)
    
    # 1. 加载原始数据
    print("\n[1] 加载原始数据...")
    input_dir = os.path.join(
        os.path.dirname(__file__), 
        '..', 
        'data', 
        'raw'
    )
    input_file = os.path.join(input_dir, 'raw_trajectories.json')
    
    if not os.path.exists(input_file):
        print(f"错误: 文件不存在 {input_file}")
        print("请先运行: python scripts/generate_synthetic_data.py")
        return
    
    with open(input_file, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    print(f"    加载 {len(dataset['trajectories'])} 条轨迹")
    
    # 2. 初始化清洗器
    print("\n[2] 初始化数据清洗器...")
    cleaner = AISTrajectoryCleaner(
        level1_eps=10.0,
        level2_eps=0.1,
        max_speed=100.0,
        min_cluster_distance=15.0
    )
    print("    清洗参数:")
    print(f"      Level 1 DBSCAN: eps={cleaner.level1_eps}")
    print(f"      Level 2 DBSCAN: eps={cleaner.level2_eps}")
    print(f"      最大速度: {cleaner.max_speed} km/h")
    print(f"      最小簇距离: {cleaner.min_cluster_distance} m")
    
    # 3. 执行清洗
    print("\n[3] 执行数据清洗...")
    cleaned_dataset = cleaner.clean_dataset(dataset)
    
    # 4. 打印摘要
    cleaner.print_summary()
    
    # 5. 保存清洗后的数据
    print("\n[4] 保存清洗后的数据...")
    output_dir = os.path.join(
        os.path.dirname(__file__), 
        '..', 
        'data', 
        'cleaned'
    )
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, 'cleaned_trajectories.json')
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(cleaned_dataset, f, indent=2, ensure_ascii=False)
    
    print(f"    数据已保存: {output_file}")
    
    # 6. 保存清洗统计
    stats_file = os.path.join(output_dir, 'cleaning_stats.json')
    stats_data = cleaner.stats
    stats_data['retention_stats'] = cleaner._calculate_retention_stats()
    
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats_data, f, indent=2, ensure_ascii=False)
    
    print(f"    统计已保存: {stats_file}")
    
    print("\n" + "=" * 60)
    print("数据清洗完成!")
    print("=" * 60)
    print(f"\n下一步: Token化数据")
    print(f"  python scripts/tokenizer_pipeline.py")


if __name__ == '__main__':
    main()
