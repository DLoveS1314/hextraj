"""
H3 Index Tokenization Module (完整版)

论文Step 2-3: 经纬度 -> H3 -> pseudo-octal token
论文Step 7: token -> pseudo-octal -> H3 -> 经纬度 (新增)

将经纬度坐标转换为 H3 pseudo-octal token 序列
支持双向转换（encode/decode）
"""

import numpy as np
from typing import Tuple, List, Dict

try:
    import h3
except ImportError:
    raise ImportError("请安装 h3 库：pip install h3")


def create_pseudo_octal_mapping(vocab_size: int = 270) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    创建 pseudo-octal 到 token 的固定映射表
    
    论文方法:
    - Base cell: 0-121 (122个)
    - 每个 resolution 层: 7种可能 (0-6)
    - 论文使用270词表，这里用简单但固定的方式构建
    
    参数:
        vocab_size: 词表大小
        
    返回:
        (pseudo_octal_to_token, token_to_pseudo_octal)
    """
    # 论文270词表的映射
    # 使用一种简单但固定的方式生成
    mapping = {}
    reverse_mapping = {}
    
    token_id = 0

    # Base cell token: H3 has 122 base cells.
    for base_cell in range(122):
        pseudo_octal = f"B{base_cell:02d}"
        mapping[pseudo_octal] = token_id
        reverse_mapping[token_id] = pseudo_octal
        token_id += 1

    # Resolution-level child digit tokens. Position-specific tokens preserve
    # the pseudo-octal hierarchy while staying within the paper's 270-token vocab.
    for level in range(15):
        for digit in range(8):
            pseudo_octal = f"L{level:02d}D{digit}"
            mapping[pseudo_octal] = token_id
            reverse_mapping[token_id] = pseudo_octal
            token_id += 1
    
    # 如果还没填完，填充剩余的
    while token_id < vocab_size:
        pseudo_octal = f"FILL{token_id:05d}"
        mapping[pseudo_octal] = token_id
        reverse_mapping[token_id] = pseudo_octal
        token_id += 1
    
    return mapping, reverse_mapping


class H3Tokenizer:
    """
    H3 Pseudo-octal Tokenizer (完整版)
    
    将船舶轨迹的经纬度坐标转换为 H3 token 序列
    支持双向转换：
        encode: 经纬度 -> token
        decode: token -> 经纬度 (Step 7)
    
    参数:
        resolution: H3 resolution (论文使用 resolution=10)
        vocab_size: 词表大小 (论文使用270)
    """
    
    def __init__(self, resolution: int = 10, vocab_size: int = 270):
        self.resolution = resolution
        self.vocab_size = vocab_size
        
        # 创建固定的 pseudo-octal 映射表
        self.pseudo_octal_to_token, self.token_to_pseudo_octal = \
            create_pseudo_octal_mapping(vocab_size)
    
    def latlng_to_h3(self, lat: float, lon: float) -> str:
        """
        论文Step 2: 经纬度 -> H3 cell
        
        参数:
            lat: 纬度 (-90 到 90)
            lon: 经度 (-180 到 180)
            
        返回:
            H3 cell 字符串 (如 '8a2a1072b59ffff')
        """
        try:
            h3_cell = h3.latlng_to_cell(lat, lon, self.resolution)
            return h3_cell
        except Exception as e:
            raise ValueError(f"经纬度转换失败：lat={lat}, lon={lon}, 错误：{e}")
    
    def h3_to_latlng(self, h3_cell: str) -> Tuple[float, float]:
        """
        论文Step 7 (中间): H3 cell -> 经纬度
        
        参数:
            h3_cell: H3 cell 字符串
            
        返回:
            (lat, lon)
        """
        try:
            lat, lon = h3.cell_to_latlng(h3_cell)
            return lat, lon
        except Exception as e:
            raise ValueError(f"H3 cell 转换失败：{h3_cell}, 错误：{e}")
    
    def h3_to_pseudo_octal(self, h3_cell: str) -> str:
        """
        论文Step 3: H3 -> pseudo-octal
        
        论文方法:
        1. 丢弃前 12 bits
        2. Base cell 编码为 2 字符 hex string
        3. 每个 resolution level 编码为 octal digit (0-6)
        
        参数:
            h3_cell: H3 cell 字符串
            
        返回:
            pseudo-octal 字符串
        """
        try:
            h3_int = h3.str_to_int(h3_cell)
        except:
            # 兼容旧版API
            h3_int = h3.h3_to_int(h3_cell)
        
        # 提取 base cell 和 resolution digits
        # H3 cell 64位结构:
        # 1 bit reserved (0)
        # 4 bits mode
        # 3 bits edge (unused)
        # 7 bits base cell
        # 3 bits per resolution (up to 15)
        # ...
        
        # 提取 base cell (简化版)
        base_cell = (h3_int >> 52) & 0x7F  # 7 bits
        
        # 提取 resolution digits (简化版)
        res_digits = []
        for i in range(min(self.resolution, 3)):
            shift = 48 - i * 3
            digit = (h3_int >> shift) & 0x07
            res_digits.append(str(digit))
        
        # 构建 pseudo-octal (简化但固定的格式)
        pseudo_octal = f"B{base_cell:02d}"
        if res_digits:
            pseudo_octal += "R" + "R".join(res_digits)
        
        return pseudo_octal
    
    def pseudo_octal_to_h3(self, pseudo_octal: str) -> str:
        """
        论文Step 7 (中间): pseudo-octal -> H3
        
        注意：这是一个近似还原
        pseudo-octal 丢失了一些信息，只能还原到大致的H3区域
        
        参数:
            pseudo_octal: pseudo-octal 字符串
            
        返回:
            H3 cell 字符串
        """
        # 从 pseudo-octal 中提取 base cell 和 resolution digits
        # 由于信息丢失，这只能返回一个近似的H3 cell
        if pseudo_octal.startswith("FILL"):
            # 填充项，返回一个默认的H3 cell
            default_lat, default_lon = 50.0, 0.0  # 英吉利海峡中心
            return h3.latlng_to_cell(default_lat, default_lon, self.resolution)
        
        # 解析 base cell
        try:
            if "B" in pseudo_octal and "R" in pseudo_octal:
                b_part = pseudo_octal.split("R")[0]
                base_cell = int(b_part[1:])
            else:
                base_cell = 20  # 默认 base cell
        except:
            base_cell = 20
        
        # 构建一个H3 cell (这是一个近似)
        # 由于 pseudo-octal 信息不全，我们用 base cell 中心
        # 更准确的实现需要完整的H3编码算法
        
        # 简单方案：使用 base cell 的中心
        # 注意：真实实现更复杂
        try:
            # 获取 base cell 中心
            cell_center = h3.base_cell_to_cells(base_cell)[0]  # base cell id
            # 然后取该 cell 的中心
            lat, lon = h3.cell_to_latlng(cell_center)
            # 最后用 resolution 10
            return h3.latlng_to_cell(lat, lon, self.resolution)
        except:
            # 如果失败，返回默认
            return h3.latlng_to_cell(50.0, 0.0, self.resolution)
    
    def encode(self, lat: float, lon: float) -> int:
        """
        论文Step 2-3: 经纬度 -> H3 -> pseudo-octal -> token
        
        参数:
            lat: 纬度
            lon: 经度
            
        返回:
            token ID
        """
        # 经纬度 -> H3
        h3_cell = self.latlng_to_h3(lat, lon)
        
        # H3 -> pseudo-octal
        pseudo_octal = self.h3_to_pseudo_octal(h3_cell)
        
        # pseudo-octal -> token
        if pseudo_octal in self.pseudo_octal_to_token:
            token_id = self.pseudo_octal_to_token[pseudo_octal]
        else:
            # 如果没在映射表中，哈希到范围内
            token_id = hash(pseudo_octal) % self.vocab_size
        
        return token_id
    
    def decode(self, token_id: int) -> Tuple[float, float]:
        """
        论文Step 7: token -> pseudo-octal -> H3 -> 经纬度
        
        参数:
            token_id: token ID
            
        返回:
            (lat, lon)
        """
        # token -> pseudo-octal
        if token_id in self.token_to_pseudo_octal:
            pseudo_octal = self.token_to_pseudo_octal[token_id]
        else:
            # 没找到，使用默认
            pseudo_octal = "FILL00000"
        
        # pseudo-octal -> H3
        h3_cell = self.pseudo_octal_to_h3(pseudo_octal)
        
        # H3 -> 经纬度
        lat, lon = self.h3_to_latlng(h3_cell)
        
        return lat, lon
    
    def encode_trajectory(self, trajectory: List[Tuple[float, float]]) -> List[int]:
        """
        将轨迹编码为 token IDs
        
        参数:
            trajectory: [(lat, lon), ...]
            
        返回:
            [token_id, ...]
        """
        token_ids = []
        for lat, lon in trajectory:
            token_id = self.encode(lat, lon)
            token_ids.append(token_id)
        return token_ids

    def encode_cell_tokens(self, lat: float, lon: float) -> List[int]:
        """
        Encode one coordinate as pseudo-octal H3 fragment tokens.

        This mirrors the paper's key idea more closely than one hashed token per
        cell: a cell becomes one base-cell token plus resolution-level digit
        tokens. The result is still bounded by the 270-token vocabulary.
        """
        h3_cell = self.latlng_to_h3(lat, lon)
        h3_int = h3.str_to_int(h3_cell) if hasattr(h3, 'str_to_int') else h3.h3_to_int(h3_cell)
        base_cell = (h3_int >> 45) & 0x7F
        token_ids = [self.pseudo_octal_to_token.get(f"B{base_cell:02d}", 0)]

        for level in range(self.resolution):
            shift = 3 * (15 - level - 1)
            digit = (h3_int >> shift) & 0x07
            token_ids.append(self.pseudo_octal_to_token[f"L{level:02d}D{digit}"])

        return token_ids
    
    def decode_trajectory(self, token_ids: List[int]) -> List[Tuple[float, float]]:
        """
        将 token IDs 解码为轨迹
        
        参数:
            token_ids: [token_id, ...]
            
        返回:
            [(lat, lon), ...]
        """
        trajectory = []
        for token_id in token_ids:
            lat, lon = self.decode(token_id)
            trajectory.append((lat, lon))
        return trajectory
    
    def chunk_sequence(self, token_ids: List[int], 
                      max_length: int = 2560, 
                      overlap: int = 0) -> List[List[int]]:
        """
        论文Step 4: 序列切分
        
        将 token 序列切分为固定长度的块
        
        参数:
            token_ids: token ID 列表
            max_length: 最大序列长度
            overlap: 重叠长度
            
        返回:
            [chunk1, chunk2, ...]
        """
        chunks = []
        i = 0
        
        while i < len(token_ids):
            chunk = token_ids[i:i + max_length]
            chunks.append(chunk)
            i += max_length - overlap
        
        return chunks
    
    def get_vocab_size(self) -> int:
        """返回词表大小"""
        return self.vocab_size


class TrajectoryDataset:
    """
    轨迹数据集类
    
    用于加载和预处理 AIS 轨迹数据
    """
    
    def __init__(self, tokenizer: H3Tokenizer, context_length: int = 60, 
                 prediction_length: int = 90, time_interval: int = 60):
        """
        参数:
            tokenizer: H3Tokenizer 实例
            context_length: 输入 context 时长 (分钟)
            prediction_length: 预测时长 (分钟)
            time_interval: 时间间隔 (秒)
        """
        self.tokenizer = tokenizer
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.time_interval = time_interval
        
    def create_sample(self, trajectory: list) -> dict:
        """
        从轨迹创建训练样本
        
        参数:
            trajectory: [(lat, lon, timestamp), ...] 列表
            
        返回:
            {'input_ids': ..., 'labels': ...} 字典
        """
        # 转换为 token 序列
        token_ids = []
        for point in trajectory:
            if len(point) == 2:
                lat, lon = point
            else:
                lat, lon, _ = point
            token_id = self.tokenizer.encode(lat, lon)
            token_ids.append(token_id)
        
        # 切分为 context 和 prediction
        if len(token_ids) < self.context_length + self.prediction_length:
            # 太短，补全或截断
            if len(token_ids) < 2:
                return None
            
            context_tokens = token_ids[:min(self.context_length, len(token_ids)-1)]
            prediction_tokens = token_ids[-min(self.prediction_length, len(token_ids)-len(context_tokens)):]
        else:
            context_tokens = token_ids[:self.context_length]
            prediction_tokens = token_ids[self.context_length:self.context_length + self.prediction_length]
        
        return {
            'input_ids': context_tokens,
            'labels': prediction_tokens
        }
