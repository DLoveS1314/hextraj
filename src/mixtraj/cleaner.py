"""
数据清洗工具函数

论文Step 1: AIS数据清洗 - 6步清洗流程

主要功能:
1. DBSCAN聚类
2. 速度计算
3. 重复检测
4. 轨迹过滤
"""

import numpy as np
from typing import List, Dict, Tuple, Any


# 检查是否安装了scikit-learn
try:
    from sklearn.cluster import DBSCAN
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not found. DBSCAN functions will be disabled.")


def haversine_distance(coord1: Tuple[float, float], 
                      coord2: Tuple[float, float]) -> float:
    """
    计算两个经纬度点之间的Haversine距离
    
    参数:
        coord1: (lat1, lon1)
        coord2: (lat2, lon2)
        
    返回:
        距离(米)
    """
    lat1, lon1 = coord1
    lat2, lon2 = coord2
    
    # 地球半径 (米)
    R = 6371000.0
    
    # 转换为弧度
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)
    
    # Haversine公式
    a = np.sin(delta_phi / 2)**2 + \
        np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    
    distance = R * c
    return distance


def calculate_speed(prev_point: Dict, 
                   curr_point: Dict, 
                   time_interval: int = 60) -> float:
    """
    计算两点之间的速度
    
    参数:
        prev_point: 前一个点
        curr_point: 当前点
        time_interval: 时间间隔(秒)
        
    返回:
        速度(km/h)
    """
    # 计算距离
    lat1, lon1 = prev_point['lat'], prev_point['lon']
    lat2, lon2 = curr_point['lat'], curr_point['lon']
    distance = haversine_distance((lat1, lon1), (lat2, lon2))
    
    # 计算时间差
    time_delta = curr_point['timestamp'] - prev_point['timestamp']
    if time_delta <= 0:
        time_delta = time_interval  # 使用默认间隔
    
    # 计算速度 (m/s -> km/h)
    speed_ms = distance / time_delta
    speed_kmh = speed_ms * 3.6
    
    return speed_kmh


def dbscan_clustering(points: List[Dict], 
                     eps: float = 0.1, 
                     min_samples: int = 3) -> Tuple[List[int], np.ndarray]:
    """
    使用DBSCAN聚类去除异常点
    
    参数:
        points: 点列表
        eps: epsilon (度)
        min_samples: 最小样本数
        
    返回:
        (labels, coordinates)
    """
    if not SKLEARN_AVAILABLE:
        print("Warning: scikit-learn not available. Returning all points as valid.")
        # 如果没有sklearn，返回所有点为有效
        return [0] * len(points), np.array([[p['lat'], p['lon']] for p in points])
    
    # 提取坐标
    coords = np.array([[p['lat'], p['lon']] for p in points])
    
    # 转换为弧度（更好的距离度量）
    coords_rad = np.radians(coords)
    
    # 使用haversine距离
    # 注意：scikit-learn的DBSCAN需要距离矩阵或预处理数据
    # 这里简化处理，使用欧氏距离（对于小区域，差异较小）
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(coords)
    
    return labels, coords


def find_duplicate_timestamps(points: List[Dict], 
                             threshold: int = 1) -> List[int]:
    """
    查找重复的时间戳
    
    参数:
        points: 点列表
        threshold: 时间差阈值(秒)
        
    返回:
        需要移除的索引列表
    """
    if len(points) < 2:
        return []
    
    duplicates = []
    timestamps = [p['timestamp'] for p in points]
    
    for i in range(1, len(points)):
        if abs(timestamps[i] - timestamps[i-1]) <= threshold:
            duplicates.append(i)  # 标记后一个点为重复
    
    return duplicates


def remove_duplicates(points: List[Dict]) -> Tuple[List[Dict], int]:
    """
    移除重复的时间戳
    
    参数:
        points: 点列表
        
    返回:
        (cleaned_points, num_removed)
    """
    duplicates = find_duplicate_timestamps(points)
    
    if not duplicates:
        return points, 0
    
    # 保留非重复点
    cleaned_points = []
    removed_indices = set(duplicates)
    
    for i, point in enumerate(points):
        if i not in removed_indices:
            cleaned_points.append(point)
    
    return cleaned_points, len(duplicates)


def remove_zero_speed_points(points: List[Dict]) -> Tuple[List[Dict], int]:
    """
    移除SOG=0的点
    
    参数:
        points: 点列表
        
    返回:
        (cleaned_points, num_removed)
    """
    cleaned_points = []
    num_removed = 0
    
    for point in points:
        if point.get('sog', 0.0) > 0.1:  # 允许小误差
            cleaned_points.append(point)
        else:
            num_removed += 1
    
    return cleaned_points, num_removed


def filter_by_speed(points: List[Dict], 
                   max_speed: float = 100.0) -> Tuple[List[Dict], int]:
    """
    按速度过滤（移除速度过高的点）
    
    参数:
        points: 点列表
        max_speed: 最大允许速度(km/h)
        
    返回:
        (cleaned_points, num_removed)
    """
    if len(points) < 2:
        return points, 0
    
    cleaned_points = [points[0]]  # 保留第一个点
    num_removed = 0
    
    for i in range(1, len(points)):
        speed = calculate_speed(points[i-1], points[i])
        
        if speed <= max_speed:
            cleaned_points.append(points[i])
        else:
            num_removed += 1
    
    return cleaned_points, num_removed


def calculate_cluster_centroid(points: List[Dict]) -> Tuple[float, float]:
    """
    计算簇的中心点
    
    参数:
        points: 属于同一簇的点列表
        
    返回:
        (lat, lon)
    """
    if not points:
        return 0.0, 0.0
    
    lats = [p['lat'] for p in points]
    lons = [p['lon'] for p in points]
    
    centroid_lat = np.mean(lats)
    centroid_lon = np.mean(lons)
    
    return centroid_lat, centroid_lon


def filter_small_clusters(points: List[Dict], 
                         labels: np.ndarray, 
                         min_distance: float = 15.0) -> Tuple[List[Dict], int]:
    """
    过滤小簇（centroid距离过小的）
    
    参数:
        points: 点列表
        labels: DBSCAN标签
        min_distance: 最小距离(米)
        
    返回:
        (cleaned_points, num_removed)
    """
    if not SKLEARN_AVAILABLE:
        return points, 0
    
    # 分组簇
    clusters = {}
    for i, label in enumerate(labels):
        if label not in clusters:
            clusters[label] = []
        clusters[label].append(points[i])
    
    # 检查每个簇
    cleaned_points = []
    num_removed = 0
    
    for label, cluster_points in clusters.items():
        if label == -1:  # 噪声点
            num_removed += len(cluster_points)
            continue
        
        # 计算簇大小（点到centroid的最大距离）
        centroid = calculate_cluster_centroid(cluster_points)
        
        max_dist = 0.0
        for p in cluster_points:
            dist = haversine_distance((p['lat'], p['lon']), centroid)
            if dist > max_dist:
                max_dist = dist
        
        # 如果簇太小，移除
        if max_dist < min_distance and len(cluster_points) > 1:
            num_removed += len(cluster_points)
        else:
            cleaned_points.extend(cluster_points)
    
    return cleaned_points, num_removed


def clean_single_trajectory(trajectory: Dict, 
                          level1_eps: float = 10.0, 
                          level2_eps: float = 0.1,
                          max_speed: float = 100.0,
                          min_cluster_distance: float = 15.0) -> Tuple[Dict, Dict]:
    """
    清洗单条轨迹（完整6步）
    
    参数:
        trajectory: 原始轨迹
        level1_eps: Level 1 DBSCAN epsilon
        level2_eps: Level 2 DBSCAN epsilon
        max_speed: 最大速度(km/h)
        min_cluster_distance: 最小簇距离(米)
        
    返回:
        (cleaned_trajectory, stats)
    """
    points = trajectory['points'].copy()
    stats = {
        'original_points': len(points),
        'step1_removed': 0,
        'step2_removed': 0,
        'step3_removed': 0,
        'step4_removed': 0,
        'step5_removed': 0,
        'step6_removed': 0,
        'final_points': 0
    }
    
    # Step 1: Level 1 DBSCAN - 过滤全局离群点
    if SKLEARN_AVAILABLE and len(points) >= 5:
        labels, _ = dbscan_clustering(points, eps=level1_eps, min_samples=5)
        # 只保留核心簇（噪声点标记为-1）
        original_len = len(points)
        points = [p for i, p in enumerate(points) if labels[i] != -1]
        stats['step1_removed'] = original_len - len(points)
    
    # Step 2: 移除重复时间戳
    points, num_removed = remove_duplicates(points)
    stats['step2_removed'] = num_removed
    
    # Step 3: 移除SOG=0的点
    points, num_removed = remove_zero_speed_points(points)
    stats['step3_removed'] = num_removed
    
    # Step 4: Level 2 DBSCAN - 过滤抖动
    if SKLEARN_AVAILABLE and len(points) >= 3:
        labels, _ = dbscan_clustering(points, eps=level2_eps, min_samples=3)
        # 过滤小簇
        points, num_removed = filter_small_clusters(
            points, labels, min_distance=min_cluster_distance
        )
        stats['step4_removed'] = num_removed
    
    # Step 5-6: 速度过滤
    points, num_removed = filter_by_speed(points, max_speed=max_speed)
    stats['step5_removed'] = num_removed  # 合并step5和step6
    
    # 计算最终数量
    stats['final_points'] = len(points)
    
    # 构建清洗后的轨迹
    cleaned_trajectory = {
        'mmsi': trajectory['mmsi'],
        'vessel_type': trajectory.get('vessel_type', 'unknown'),
        'points': points
    }
    
    return cleaned_trajectory, stats
