#!/usr/bin/env python
"""
生成模拟 AIS 船舶轨迹数据（带异常注入）

论文Step 1: AIS数据清洗 - 生成原始数据

异常类型:
1. Position Teleportation - GPS跳变
2. Erratic Jumps - 异常抖动
3. Duplicate Timestamps - 重复时间戳
4. Zero Speed - 静止记录

使用方法:
    python scripts/generate_synthetic_data.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import json
import random
import numpy as np
from datetime import datetime, timedelta


class SyntheticAISGenerator:
    """
    模拟AIS数据生成器
    
    生成船舶轨迹数据，并注入4类异常
    """
    
    def __init__(self, 
                 area_bounds=(48.0, -6.0, 52.0, 2.0),
                 time_interval=60,
                 speed_range=(5.0, 25.0)):
        """
        参数:
            area_bounds: (lat_min, lon_min, lat_max, lon_max)
            time_interval: 时间间隔(秒)
            speed_range: 速度范围(节)
        """
        self.area_bounds = area_bounds
        self.time_interval = time_interval
        self.speed_range = speed_range
        
        # 异常注入概率
        self.anomaly_config = {
            'teleportation_prob': 0.05,      # 5%概率发生teleportation
            'erratic_jump_prob': 0.10,      # 10%概率发生erratic jumps
            'duplicate_prob': 0.08,          # 8%概率发生duplicate
            'zero_speed_prob': 0.15         # 15%概率发生zero speed
        }
        
        # Vessel types
        self.vessel_types = ['cargo', 'tanker', 'container', 'passenger', 'fishing']
    
    def generate_mmsi(self):
        """生成随机的MMSI编号"""
        return ''.join([str(random.randint(0, 9)) for _ in range(9)])
    
    def generate_base_trajectory(self, n_points=150):
        """
        生成基础轨迹（无异常）
        
        参数:
            n_points: 轨迹点数
            
        返回:
            [(timestamp, lat, lon, sog, cog), ...]
        """
        lat_min, lon_min, lat_max, lon_max = self.area_bounds
        
        # 随机起点
        current_lat = random.uniform(lat_min, lat_max)
        current_lon = random.uniform(lon_min, lon_max)
        
        # 随机航向和速度
        heading = random.uniform(0, 2 * np.pi)
        speed = random.uniform(*self.speed_range)
        
        trajectory = []
        timestamp = int(datetime.now().timestamp())
        
        for i in range(n_points):
            # 记录当前点
            trajectory.append({
                'timestamp': timestamp,
                'lat': current_lat,
                'lon': current_lon,
                'sog': speed,
                'cog': np.degrees(heading) % 360,
                'anomaly_type': None
            })
            
            # 更新位置
            speed_ms = speed * 0.514444  # 节转m/s
            delta_lat = (speed_ms * self.time_interval * np.cos(heading)) / 111000
            delta_lon = (speed_ms * self.time_interval * np.sin(heading)) / \
                       (111000 * np.cos(np.radians(current_lat)))
            
            current_lat += delta_lat
            current_lon += delta_lon
            timestamp += self.time_interval
            
            # 边界检查
            if not (lat_min <= current_lat <= lat_max and 
                    lon_min <= current_lon <= lon_max):
                # 反弹或重置
                if random.random() < 0.5:
                    # 反弹
                    heading = random.uniform(0, 2 * np.pi)
                else:
                    # 重置到随机位置
                    current_lat = random.uniform(lat_min, lat_max)
                    current_lon = random.uniform(lon_min, lon_max)
            
            # 偶尔改变航向（模拟真实船舶行为）
            if random.random() < 0.1:
                heading += random.uniform(-0.5, 0.5)
                speed = random.uniform(*self.speed_range)
        
        return trajectory
    
    def inject_teleportation(self, trajectory):
        """
        注入Position Teleportation异常
        
        船舶位置突然跳到几十公里外
        """
        if random.random() > self.anomaly_config['teleportation_prob']:
            return trajectory
        
        # 随机选择一个点进行teleportation
        idx = random.randint(1, len(trajectory) - 2)
        
        lat_min, lon_min, lat_max, lon_max = self.area_bounds
        
        # 跳变到远处（50-100km外）
        jump_lat = trajectory[idx]['lat'] + random.uniform(0.5, 1.0)
        jump_lon = trajectory[idx]['lon'] + random.uniform(0.5, 1.0)
        
        # 确保跳变点在区域内
        jump_lat = max(lat_min, min(lat_max, jump_lat))
        jump_lon = max(lon_min, min(lon_max, jump_lon))
        
        trajectory[idx]['lat'] = jump_lat
        trajectory[idx]['lon'] = jump_lon
        trajectory[idx]['anomaly_type'] = 'teleportation'
        
        return trajectory
    
    def inject_erratic_jumps(self, trajectory):
        """
        注入Erratic Jumps异常
        
        短时间内频繁小幅跳动
        """
        if random.random() > self.anomaly_config['erratic_jump_prob']:
            return trajectory
        
        # 随机选择一个点作为抖动中心
        idx = random.randint(2, len(trajectory) - 3)
        
        # 连续3-5个点进行小幅抖动
        n_jumps = random.randint(3, 5)
        base_lat = trajectory[idx]['lat']
        base_lon = trajectory[idx]['lon']
        
        for i in range(n_jumps):
            if idx + i < len(trajectory):
                # 抖动幅度：约100-500米
                delta_lat = random.uniform(-0.005, 0.005)
                delta_lon = random.uniform(-0.005, 0.005)
                
                trajectory[idx + i]['lat'] += delta_lat
                trajectory[idx + i]['lon'] += delta_lon
                trajectory[idx + i]['anomaly_type'] = 'erratic_jumps'
        
        return trajectory
    
    def inject_duplicates(self, trajectory):
        """
        注入Duplicate Timestamps异常
        
        同一时间戳多个位置
        """
        if random.random() > self.anomaly_config['duplicate_prob']:
            return trajectory
        
        # 随机选择一个点
        idx = random.randint(1, len(trajectory) - 2)
        
        # 在其后插入一个重复点（相同时间戳）
        duplicate = trajectory[idx].copy()
        duplicate['lat'] += random.uniform(-0.001, 0.001)  # 稍微偏移
        duplicate['lon'] += random.uniform(-0.001, 0.001)
        duplicate['anomaly_type'] = 'duplicates'
        
        # 插入到原位置之后
        trajectory.insert(idx + 1, duplicate)
        
        return trajectory
    
    def inject_zero_speed(self, trajectory):
        """
        注入Zero Speed异常
        
        SOG=0但船在移动（或者船没动但有速度记录）
        """
        if random.random() > self.anomaly_config['zero_speed_prob']:
            return trajectory
        
        # 随机选择几个点设为零速度
        n_zero = random.randint(2, 5)
        indices = random.sample(range(1, len(trajectory) - 1), min(n_zero, len(trajectory) - 2))
        
        for idx in indices:
            trajectory[idx]['sog'] = 0.0
            trajectory[idx]['anomaly_type'] = 'zero_speed'
        
        return trajectory
    
    def generate_single_trajectory_with_anomalies(self, n_points=150):
        """
        生成单条带异常的轨迹
        
        参数:
            n_points: 轨迹点数
            
        返回:
            {'mmsi': ..., 'vessel_type': ..., 'points': [...]}
        """
        # 生成基础轨迹
        trajectory = self.generate_base_trajectory(n_points)
        
        # 随机注入异常（每条轨迹最多2种异常）
        anomaly_functions = [
            self.inject_teleportation,
            self.inject_erratic_jumps,
            self.inject_duplicates,
            self.inject_zero_speed
        ]
        
        # 随机选择1-2种异常注入
        n_anomalies = random.randint(1, 2)
        selected_anomalies = random.sample(anomaly_functions, n_anomalies)
        
        for anomaly_func in selected_anomalies:
            trajectory = anomaly_func(trajectory)
        
        return {
            'mmsi': self.generate_mmsi(),
            'vessel_type': random.choice(self.vessel_types),
            'points': trajectory
        }
    
    def generate_dataset(self, n_trajectories=1000, points_per_trajectory=150):
        """
        生成轨迹数据集
        
        参数:
            n_trajectories: 轨迹数量
            points_per_trajectory: 每条轨迹的点数
            
        返回:
            {'metadata': ..., 'trajectories': [...]}
        """
        trajectories = []
        anomaly_counts = {
            'teleportation': 0,
            'erratic_jumps': 0,
            'duplicates': 0,
            'zero_speed': 0,
            'null': 0
        }
        
        for i in range(n_trajectories):
            traj = self.generate_single_trajectory_with_anomalies(points_per_trajectory)
            trajectories.append(traj)
            
            # 统计异常
            for point in traj['points']:
                anomaly_type = point.get('anomaly_type')
                if anomaly_type:
                    anomaly_counts[anomaly_type] += 1
                else:
                    anomaly_counts['null'] += 1
            
            if (i + 1) % 100 == 0:
                print(f"    已生成 {i + 1}/{n_trajectories} 条轨迹")
        
        return {
            'metadata': {
                'n_trajectories': n_trajectories,
                'points_per_trajectory': points_per_trajectory,
                'area_bounds': list(self.area_bounds),
                'time_interval': self.time_interval,
                'h3_resolution': 10,
                'anomaly_types': list(anomaly_counts.keys()),
                'anomaly_config': self.anomaly_config,
                'generation_time': datetime.now().isoformat()
            },
            'anomaly_stats': anomaly_counts,
            'trajectories': trajectories
        }


def main():
    print("=" * 60)
    print("MixTRAJ: 生成模拟AIS轨迹数据（带异常）")
    print("=" * 60)
    
    # 1. 初始化生成器
    print("\n[1] 初始化数据生成器...")
    generator = SyntheticAISGenerator(
        area_bounds=(48.0, -6.0, 52.0, 2.0),  # 英吉利海峡
        time_interval=60,
        speed_range=(5.0, 25.0)
    )
    print(f"    异常注入概率:")
    for anomaly, prob in generator.anomaly_config.items():
        print(f"      - {anomaly}: {prob*100}%")
    
    # 2. 生成数据集
    print("\n[2] 生成轨迹数据...")
    n_trajectories = 1000
    points_per_trajectory = 150
    
    data = generator.generate_dataset(
        n_trajectories=n_trajectories,
        points_per_trajectory=points_per_trajectory
    )
    
    print(f"    生成 {n_trajectories} 条轨迹")
    print(f"    每条轨迹 {points_per_trajectory} 个点")
    
    # 3. 统计异常
    print("\n[3] 异常统计:")
    stats = data['anomaly_stats']
    total_points = sum(stats.values())
    for anomaly_type, count in stats.items():
        pct = (count / total_points * 100) if total_points > 0 else 0
        print(f"    - {anomaly_type}: {count} ({pct:.1f}%)")
    
    # 4. 保存数据
    print("\n[4] 保存数据...")
    output_dir = os.path.join(
        os.path.dirname(__file__), 
        '..', 
        'data', 
        'raw'
    )
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, 'raw_trajectories.json')
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"    数据已保存: {output_file}")
    
    # 5. 保存生成统计
    stats_file = os.path.join(output_dir, 'generation_stats.json')
    stats_data = {
        'n_trajectories': n_trajectories,
        'points_per_trajectory': points_per_trajectory,
        'total_points': total_points,
        'anomaly_stats': stats,
        'anomaly_config': generator.anomaly_config,
        'output_file': output_file
    }
    
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats_data, f, indent=2, ensure_ascii=False)
    
    print(f"    统计已保存: {stats_file}")
    
    print("\n" + "=" * 60)
    print("数据生成完成!")
    print("=" * 60)
    print(f"\n下一步: 运行数据清洗流程")
    print(f"  python scripts/data_cleaner.py")


if __name__ == '__main__':
    main()
