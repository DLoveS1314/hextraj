"""
constraints —— 令牌选择约束与评分模块。

在预测阶段对 Top-K 候选令牌进行空间合理性约束：
强制连续性（相邻网格）、层级一致性（父子网格匹配），
并基于网格距离和层级对齐进行评分排序。
"""

from __future__ import annotations

from dataclasses import dataclass

from .encode import EOS, LOS
from .hexgrid import cell_distance, cell_neighbors, cell_parent


def token_cell(token: str) -> str | None:
    """从令牌字符串中提取 H3 网格 ID。

    令牌格式为 "cell_id|in_edge|out_edge"，特殊令牌返回 None。

    @param token: 令牌字符串
    @return 网格 ID 或 None
    """
    if token in {EOS, LOS}:
        return None
    return token.split("|", 1)[0] if "|" in token else token


@dataclass(frozen=True)
class Candidate:
    """候选令牌及其概率和综合得分。

    @param token: 令牌字符串
    @param log_prob: 模型输出的对数概率
    @param score: 经过空间约束调整后的综合得分
    """
    token: str
    log_prob: float
    score: float


def is_continuous(prev_token: str | None, next_token: str) -> bool:
    """检查下一个令牌是否与上一个令牌在空间上连续。

    连续性定义为 next 网格是 prev 网格的邻居（grid_disk=1）。

    @param prev_token: 上一个令牌（可为 None）
    @param next_token: 候选的下一个令牌
    @return 是否连续
    """
    prev_cell = token_cell(prev_token) if prev_token else None
    next_cell = token_cell(next_token)
    if prev_cell is None or next_cell is None:
        return True
    return next_cell in cell_neighbors(prev_cell)


def parent_matches(child_token: str, parent_token: str | None, parent_res: int) -> bool:
    """检查子层级的令牌是否在父层级对应网格的邻近范围内。

    父网格应等于子网格的父级，或为父级的邻居。

    @param child_token: 子层级令牌
    @param parent_token: 父层级令牌（可为 None）
    @param parent_res: 父层级分辨率
    @return 是否匹配
    """
    child_cell = token_cell(child_token)
    parent_cell = token_cell(parent_token) if parent_token else None
    if child_cell is None or parent_cell is None:
        return True
    try:
        child_parent = cell_parent(child_cell, parent_res)
    except Exception:
        return False
    return child_parent == parent_cell or child_parent in cell_neighbors(parent_cell)


def score_candidate(
    prev_token: str | None,
    candidate: str,
    log_prob: float,
    parent_token: str | None = None,
    parent_res: int | None = None,
) -> Candidate:
    """对候选令牌计算综合得分。

    基准得分为对数概率，然后根据空间约束调整：
    - 距离很远的网格扣分较多
    - 距离为 0（停留）加分
    - 距离为 1（相邻）微加
    - 与父层级匹配的加分，不匹配的扣分

    @param prev_token: 上一个令牌
    @param candidate: 候选令牌
    @param log_prob: 模型对数概率
    @param parent_token: 父层级当前令牌
    @param parent_res: 父层级分辨率
    @return 评分后的 Candidate 对象
    """
    score = float(log_prob)
    prev_cell = token_cell(prev_token) if prev_token else None
    next_cell = token_cell(candidate)
    if prev_cell is not None and next_cell is not None:
        dist = cell_distance(prev_cell, next_cell)
        if dist is None:
            score -= 10.0
        elif dist == 0:
            score += 0.5
        elif dist == 1:
            score += 0.3
        else:
            score -= float(dist)
    if parent_token is not None and parent_res is not None:
        score += 0.8 if parent_matches(candidate, parent_token, parent_res) else -2.0
    return Candidate(candidate, float(log_prob), score)


def filter_and_select(
    prev_token: str | None,
    top_candidates: list[tuple[str, float]],
    parent_token: str | None = None,
    parent_res: int | None = None,
) -> str:
    """从 Top-K 候选令牌中选择最终的预测令牌。

    筛选策略：
    1. 优先保留所有空间连续的候选
    2. 如果父层级信息可用，在连续候选中进一步筛选层级匹配的
    3. 若无有效候选则回退到全部候选
    4. 按 score 降序取最优

    @param prev_token: 上一个令牌
    @param top_candidates: [(令牌, 对数概率), ...] 列表
    @param parent_token: 父层级当前令牌
    @param parent_res: 父层级分辨率
    @return 选择的令牌字符串
    """
    if not top_candidates:
        return EOS
    scored = [score_candidate(prev_token, token, lp, parent_token, parent_res) for token, lp in top_candidates]
    valid = [c for c in scored if is_continuous(prev_token, c.token)]
    if parent_token is not None and parent_res is not None:
        parent_valid = [c for c in valid if parent_matches(c.token, parent_token, parent_res)]
        if parent_valid:
            valid = parent_valid
    if not valid:
        valid = scored
    return max(valid, key=lambda c: c.score).token