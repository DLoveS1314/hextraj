"""
数据生成与处理模块

包含：
1. 模拟 AIS 轨迹数据生成器
2. 数据加载器
"""

import numpy as np
from typing import List, Tuple, Dict
import random


class SyntheticTrajectoryGenerator:
    """
    合成轨迹数据生成器
    
    生成模拟的船舶 AIS 轨迹数据用于测试和演示
    """
    
    def __init__(self, area_bounds: Tuple = (48.0, -6.0, 52.0, 2.0),
                 time_interval: int = 60):
        """
        参数:
            area_bounds: (lat_min, lon_min, lat_max, lon_max) 海域范围
            time_interval: 时间间隔 (秒)
        """
        self.area_bounds = area_bounds
        self.time_interval = time_interval
        
    def generate_trajectory(self, n_points: int = 100, 
                           start_lat: float = None,
                           start_lon: float = None,
                           speed_range: Tuple = (5.0, 25.0)) -> List[Tuple]:
        """
        生成单条模拟轨迹
        
        参数:
            n_points: 轨迹点数
            start_lat: 起始纬度
            start_lon: 起始经度
            speed_range: 速度范围 (节)
            
        返回:
            [(lat, lon, timestamp), ...] 列表
        """
        lat_min, lon_min, lat_max, lon_max = self.area_bounds
        
        # 随机起点
        if start_lat is None:
            start_lat = random.uniform(lat_min, lat_max)
        if start_lon is None:
            start_lon = random.uniform(lon_min, lon_max)
        
        trajectory = []
        current_lat = start_lat
        current_lon = start_lon
        timestamp = 0
        
        # 随机生成航向和速度
        heading = random.uniform(0, 2 * np.pi)
        speed = random.uniform(*speed_range)
        
        for i in range(n_points):
            trajectory.append((current_lat, current_lon, timestamp))
            
            # 更新位置 (简化运动模型)
            speed_ms = speed * 0.514444  # 节转 m/s
            delta_lat = (speed_ms * self.time_interval * np.cos(heading)) / 111000
            delta_lon = (speed_ms * self.time_interval * np.sin(heading)) / (111000 * np.cos(np.radians(current_lat)))
            
            current_lat += delta_lat
            current_lon += delta_lon
            timestamp += self.time_interval
            
            # 边界检查
            if not (lat_min <= current_lat <= lat_max and lon_min <= current_lon <= lon_max):
                # 随机改变航向
                heading = random.uniform(0, 2 * np.pi)
                current_lat = random.uniform(lat_min, lat_max)
                current_lon = random.uniform(lon_min, lon_max)
            
            # 偶尔改变航向和速度 (模拟真实船舶行为)
            if random.random() < 0.1:
                heading += random.uniform(-0.5, 0.5)
                speed = random.uniform(*speed_range)
        
        return trajectory
    
    def generate_dataset(self, n_trajectories: int = 1000,
                        points_per_trajectory: int = 150) -> List[List[Tuple]]:
        """
        生成轨迹数据集
        
        参数:
            n_trajectories: 轨迹数量
            points_per_trajectory: 每条轨迹的点数
            
        返回:
            [trajectory1, trajectory2, ...] 列表
        """
        dataset = []
        for _ in range(n_trajectories):
            traj = self.generate_trajectory(n_points=points_per_trajectory)
            dataset.append(traj)
        return dataset


def create_training_samples(trajectories: List[List[Tuple]], 
                           tokenizer,
                           context_length: int = 60,
                           prediction_length: int = 90) -> List[Dict]:
    """
    从轨迹创建训练样本
    
    参数:
        trajectories: 轨迹列表
        tokenizer: H3Tokenizer 实例
        context_length: context 时长 (分钟)
        prediction_length: 预测时长 (分钟)
        
    返回:
        训练样本列表
    """
    samples = []
    
    for trajectory in trajectories:
        # 转换为 token 序列
        token_ids = []
        for point in trajectory:
            lat, lon = point[0], point[1]
            token_ids.extend(tokenizer.encode_cell_tokens(lat, lon))
        
        # 切分样本 - 使用更小的步长，确保有足够样本
        min_length = context_length + prediction_length
        if len(token_ids) >= min_length:
            for i in range(0, len(token_ids) - min_length + 1, 5):
                input_ids = token_ids[i:i + context_length]
                labels = token_ids[i + context_length:i + context_length + prediction_length]
                
                if len(input_ids) == context_length and len(labels) == prediction_length:
                    samples.append({
                        'input_ids': input_ids,
                        'labels': labels
                    })
    
    return samples
