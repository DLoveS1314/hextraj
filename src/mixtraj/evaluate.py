"""
评估模块

包含：
1. Fréchet distance 计算
2. 轨迹评估指标
"""

import numpy as np
from typing import List, Tuple


def haversine_distance(lat1: float, lon1: float, 
                       lat2: float, lon2: float) -> float:
    """
    计算两点之间的 Haversine 距离 (球面距离)
    
    参数:
        lat1, lon1: 点 1 的经纬度
        lat2, lon2: 点 2 的经纬度
        
    返回:
        距离 (米)
    """
    R = 6371000  # 地球半径 (米)
    
    lat1_rad = np.radians(lat1)
    lat2_rad = np.radians(lat2)
    delta_lat = np.radians(lat2 - lat1)
    delta_lon = np.radians(lon2 - lon1)
    
    a = (np.sin(delta_lat / 2) ** 2 + 
         np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2) ** 2)
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    
    return R * c


def frechet_distance(traj1: List[Tuple[float, float]], 
                    traj2: List[Tuple[float, float]]) -> float:
    """
    计算两条轨迹之间的离散 Fréchet distance
    
    参数:
        traj1: [(lat, lon), ...] 轨迹 1
        traj2: [(lat, lon), ...] 轨迹 2
        
    返回:
        Fréchet distance (米)
    """
    n = len(traj1)
    m = len(traj2)
    
    # 距离矩阵
    dist_matrix = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            dist_matrix[i, j] = haversine_distance(
                traj1[i][0], traj1[i][1],
                traj2[j][0], traj2[j][1]
            )
    
    # 动态规划计算 Fréchet distance
    dp = np.full((n, m), np.inf)
    dp[0, 0] = dist_matrix[0, 0]
    
    for i in range(1, n):
        dp[i, 0] = max(dp[i-1, 0], dist_matrix[i, 0])
    
    for j in range(1, m):
        dp[0, j] = max(dp[0, j-1], dist_matrix[0, j])
    
    for i in range(1, n):
        for j in range(1, m):
            dp[i, j] = max(
                min(dp[i-1, j], dp[i, j-1], dp[i-1, j-1]),
                dist_matrix[i, j]
            )
    
    return dp[n-1, m-1]


def evaluate_trajectory_prediction(predicted: List[Tuple[float, float]],
                                   ground_truth: List[Tuple[float, float]]) -> dict:
    """
    评估轨迹预测结果
    
    参数:
        predicted: 预测轨迹 [(lat, lon), ...]
        ground_truth: 真实轨迹 [(lat, lon), ...]
        
    返回:
        评估指标字典
    """
    # Fréchet distance
    frechet = frechet_distance(predicted, ground_truth)
    
    # 终点误差
    endpoint_error = haversine_distance(
        predicted[-1][0], predicted[-1][1],
        ground_truth[-1][0], ground_truth[-1][1]
    )
    
    # 平均距离误差
    distances = []
    for pred, truth in zip(predicted, ground_truth):
        dist = haversine_distance(pred[0], pred[1], truth[0], truth[1])
        distances.append(dist)
    
    mean_distance = np.mean(distances)
    median_distance = np.median(distances)
    
    return {
        'frechet_distance': frechet,
        'endpoint_error': endpoint_error,
        'mean_distance': mean_distance,
        'median_distance': median_distance,
        'trajectory_length': len(predicted)
    }


def batch_evaluate(predictions: List[List[Tuple[float, float]]],
                  ground_truths: List[List[Tuple[float, float]]]) -> dict:
    """
    批量评估
    
    参数:
        predictions: 预测轨迹列表
        ground_truths: 真实轨迹列表
        
    返回:
        平均评估指标
    """
    metrics = {
        'frechet_distance': [],
        'endpoint_error': [],
        'mean_distance': []
    }
    
    for pred, truth in zip(predictions, ground_truths):
        result = evaluate_trajectory_prediction(pred, truth)
        metrics['frechet_distance'].append(result['frechet_distance'])
        metrics['endpoint_error'].append(result['endpoint_error'])
        metrics['mean_distance'].append(result['mean_distance'])
    
    return {
        'frechet_distance_mean': np.mean(metrics['frechet_distance']),
        'frechet_distance_std': np.std(metrics['frechet_distance']),
        'endpoint_error_mean': np.mean(metrics['endpoint_error']),
        'mean_distance_avg': np.mean(metrics['mean_distance']),
        'n_trajectories': len(predictions)
    }
