"""H3 pseudo-octal tokenizer used by the MixTRAJ reproduction.

This module implements the paper's core representation pipeline:

lat/lon -> H3 cell at resolution 10 -> pseudo-octal string -> token IDs

The vocabulary size is fixed to 270 as reported in the paper. The 270 entries
are not 270 H3 cells. They are symbolic fragments: special tokens, base-cell
tokens, resolution-level digit tokens, and reserved filler entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

try:
    import h3
except ImportError as exc:  # pragma: no cover - environment error
    raise ImportError("Install h3 first: pip install h3") from exc


SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def _h3_str_to_int(cell: str) -> int:
    if hasattr(h3, "str_to_int"):
        return h3.str_to_int(cell)
    return h3.h3_to_int(cell)


def _h3_int_to_str(value: int) -> str:
    if hasattr(h3, "int_to_str"):
        return h3.int_to_str(value)
    return h3.int_to_h3(value)


def create_pseudo_octal_mapping(vocab_size: int = 270) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Create a deterministic 270-entry fragment vocabulary.

    论文明确 vocabulary size = 270，组成如下：
    - 122 个基础单元 token：resolution 0 的基础格子（122 < 128 = 2^7，覆盖所有可能的 7-bit base cell）
    - 120 个层级数字 token：每层独立 8 个数字（0-7）× 15 层 = 120
    - 28 个特殊标记 token：PAD, BOS, EOS, UNK, MASK, SEP 等
    
    总计：122 + 120 + 28 = 270
    
    这种设计的价值：
    - 每层有独立的 8 个 digit token，使模型能区分不同层级
    - 层级数字的设计让模型捕获从粗粒度到细粒度的空间推理
    - 数字 7 作为空值（res 11-15 无实际空间信息）
    """
    # 验证 vocab_size
    expected_size = 122 + 120 + 28
    if vocab_size < expected_size:
        raise ValueError(f"vocab_size must be at least {expected_size} for the pseudo-octal vocabulary")
    
    token_to_id: Dict[str, int] = {}
    id_to_token: Dict[int, str] = {}

    def add(token: str) -> None:
        idx = len(token_to_id)
        token_to_id[token] = idx
        id_to_token[idx] = token

    # 1. 基础单元 token（122 个，覆盖 resolution 0 的基础格子）
    for base_cell in range(122):
        add(f"B:{base_cell:02x}")

    # 2. 层级数字 token（120 个：15 层 × 8 个数字）
    # 层级 1-15，每层有 8 个可能值（0-7）
    # 数字 7 通常作为空值（res 11-15 无实际空间信息）
    for level in range(1, 16):
        for digit in range(8):
            add(f"L{level:02d}:{digit}")

    # 3. 特殊标记 token（28 个）
    special_tokens = [
        "<pad>",     # 填充标记
        "<bos>",     # 序列开始
        "<eos>",     # 序列结束（格子级结束事件）
        "<unk>",     # 未知标记
        "<mask>",    # 掩码标记
        "<sep>",     # 分隔标记
    ]
    for token in special_tokens:
        add(token)
    
    # 额外保留的特殊标记（22 个）
    for i in range(22):
        add(f"<reserved_{i:02d}>")

    # 验证
    assert len(token_to_id) == vocab_size, f"Vocabulary size mismatch: {len(token_to_id)} != {vocab_size}"

    return token_to_id, id_to_token


@dataclass(frozen=True)
class DecodedCell:
    """Decoded H3 cell and its centroid."""

    h3_cell: str
    lat: float
    lon: float


class H3Tokenizer:
    """Tokenizer for H3 pseudo-octal trajectory fragments.

    A single H3 cell becomes 16 token IDs:

    - 1 base-cell token.
    - 15 resolution-level digit tokens.

    For the paper's resolution 10 setting, levels 11-15 are non-informative and
    appear as digit 7, matching the pseudo-octal representation described in the
    paper.
    """

    def __init__(self, resolution: int = 10, vocab_size: int = 270):
        if not 0 <= resolution <= 15:
            raise ValueError("H3 resolution must be in [0, 15]")
        self.resolution = resolution
        self.vocab_size = vocab_size
        self.cell_token_length = 16
        self.pseudo_octal_to_token, self.token_to_pseudo_octal = create_pseudo_octal_mapping(vocab_size)
        self.pad_token_id = self.pseudo_octal_to_token["<pad>"]
        self.unk_token_id = self.pseudo_octal_to_token["<unk>"]

    def get_vocab_size(self) -> int:
        return self.vocab_size

    def latlng_to_h3(self, lat: float, lon: float) -> str:
        return h3.latlng_to_cell(lat, lon, self.resolution)

    def h3_to_latlng(self, h3_cell: str) -> Tuple[float, float]:
        lat, lon = h3.cell_to_latlng(h3_cell)
        return float(lat), float(lon)

    def h3_to_pseudo_octal(self, h3_cell: str) -> str:
        """Convert an H3 cell ID to the paper's pseudo-octal string.

        Example from the paper:
        8a39690b4747fff -> 1c551026435077777
        """
        value = _h3_str_to_int(h3_cell)
        base_cell = (value >> 45) & 0x7F
        digits = "".join(str((value >> shift) & 0x7) for shift in range(42, -1, -3))
        return f"{base_cell:02x}{digits}"

    def pseudo_octal_to_h3(self, pseudo_octal: str) -> str:
        """Invert :meth:`h3_to_pseudo_octal` using the paper's Algorithm 2."""
        if len(pseudo_octal) != 17:
            raise ValueError(f"pseudo-octal string must have length 17, got {len(pseudo_octal)}")
        base_cell = pseudo_octal[:2]
        digits = pseudo_octal[2:]

        value = (((1 << 7) | 10) << 7) | int(base_cell, 16)
        for char in digits:
            value = (value << 3) | int(char, 8)

        cell = _h3_int_to_str(value)
        if not h3.is_valid_cell(cell):
            raise ValueError(f"decoded H3 cell is invalid: {cell}")
        return cell

    def pseudo_octal_to_fragments(self, pseudo_octal: str) -> List[str]:
        if len(pseudo_octal) != 17:
            raise ValueError(f"pseudo-octal string must have length 17, got {len(pseudo_octal)}")
        fragments = [f"B:{pseudo_octal[:2]}"]
        fragments.extend(f"L{level:02d}:{digit}" for level, digit in enumerate(pseudo_octal[2:], start=1))
        return fragments

    def fragments_to_pseudo_octal(self, fragments: Sequence[str]) -> str:
        if len(fragments) != self.cell_token_length:
            raise ValueError(f"expected {self.cell_token_length} fragments, got {len(fragments)}")

        base_fragment = fragments[0]
        base = base_fragment.split(":", 1)[1] if base_fragment.startswith("B:") else "00"
        digits: List[str] = []
        for level, fragment in enumerate(fragments[1:], start=1):
            expected_prefix = f"L{level:02d}:"
            default_digit = "0" if level <= self.resolution else "7"
            if fragment.startswith(expected_prefix):
                digit = fragment.split(":", 1)[1]
                if level <= self.resolution and digit == "7":
                    digit = default_digit
                digits.append(digit)
            else:
                digits.append(default_digit)
        return base + "".join(digits)

    def tokens_to_ids(self, tokens: Iterable[str]) -> List[int]:
        return [self.pseudo_octal_to_token.get(token, self.unk_token_id) for token in tokens]

    def ids_to_tokens(self, token_ids: Iterable[int]) -> List[str]:
        return [self.token_to_pseudo_octal.get(int(token_id), "<unk>") for token_id in token_ids]

    def encode_cell(self, h3_cell: str) -> List[int]:
        pseudo_octal = self.h3_to_pseudo_octal(h3_cell)
        return self.tokens_to_ids(self.pseudo_octal_to_fragments(pseudo_octal))

    def encode_cell_tokens(self, lat: float, lon: float) -> List[int]:
        return self.encode_cell(self.latlng_to_h3(lat, lon))

    def encode_trajectory(self, trajectory: Sequence[Tuple[float, float]]) -> List[int]:
        token_ids: List[int] = []
        for lat, lon in trajectory:
            token_ids.extend(self.encode_cell_tokens(float(lat), float(lon)))
        return token_ids

    def decode_cell_token_ids(self, token_ids: Sequence[int]) -> DecodedCell:
        """Decode one 16-token pseudo-octal cell representation.

        Generated model output may contain special or reserved tokens. Those are
        repaired into a valid cell by using base cell 00 and digit 7 defaults.
        This keeps demo decoding robust without pretending that invalid tokens
        are semantically meaningful.
        """
        if len(token_ids) != self.cell_token_length:
            raise ValueError(f"expected {self.cell_token_length} token IDs, got {len(token_ids)}")

        fragments = self.ids_to_tokens(token_ids)
        if not fragments[0].startswith("B:"):
            fragments[0] = "B:00"
        for idx in range(1, self.cell_token_length):
            level = idx
            if not fragments[idx].startswith(f"L{level:02d}:"):
                default_digit = "0" if level <= self.resolution else "7"
                fragments[idx] = f"L{level:02d}:{default_digit}"

        pseudo_octal = self.fragments_to_pseudo_octal(fragments)
        try:
            h3_cell = self.pseudo_octal_to_h3(pseudo_octal)
        except ValueError:
            fallback_digits = "0" * self.resolution + "7" * (15 - self.resolution)
            h3_cell = self.pseudo_octal_to_h3("00" + fallback_digits)
        lat, lon = self.h3_to_latlng(h3_cell)
        return DecodedCell(h3_cell=h3_cell, lat=lat, lon=lon)

    def decode_token_sequence(self, token_ids: Sequence[int], drop_remainder: bool = True) -> List[Tuple[float, float]]:
        trajectory: List[Tuple[float, float]] = []
        usable = len(token_ids) - (len(token_ids) % self.cell_token_length)
        if not drop_remainder and usable != len(token_ids):
            raise ValueError("token sequence length is not a multiple of one H3 cell representation")
        for start in range(0, usable, self.cell_token_length):
            decoded = self.decode_cell_token_ids(token_ids[start:start + self.cell_token_length])
            trajectory.append((decoded.lat, decoded.lon))
        return trajectory

    def allowed_token_ids_for_position(self, position_in_cell: int) -> List[int]:
        """Return valid token IDs for a position inside a 16-token cell.

        这是格子级结构化生成的关键方法，用于约束解码空间：
        - 位置 0 必须是基础单元 token
        - 位置 1-15 必须是对应层级的层级数字 token
        - res > self.resolution 时只有 digit 7（空值）有效
        
        参数:
            position_in_cell: 格子内的位置（0-15）
            
        返回:
            该位置允许的 token ID 列表
        """
        position_in_cell %= self.cell_token_length
        
        if position_in_cell == 0:
            # 位置 0：基础单元 token（B:00 到 B:7a）
            return [self.pseudo_octal_to_token[f"B:{base_cell:02x}"] for base_cell in range(122)]

        level = position_in_cell
        if level > self.resolution:
            # 超出 resolution 的层级，只有 digit 7 有效
            return [self.pseudo_octal_to_token[f"L{level:02d}:7"]]
        
        # H3 active direction digits are 0-6; 7 is reserved for unused levels.
        return [self.pseudo_octal_to_token[f"L{level:02d}:{digit}"] for digit in range(7)]

    def decode_trajectory(self, token_ids: Sequence[int]) -> List[Tuple[float, float]]:
        return self.decode_token_sequence(token_ids)

    def chunk_sequence(self, token_ids: Sequence[int], max_length: int = 2560, overlap: int = 0) -> List[List[int]]:
        if overlap >= max_length:
            raise ValueError("overlap must be smaller than max_length")
        chunks: List[List[int]] = []
        step = max_length - overlap
        for start in range(0, len(token_ids), step):
            chunks.append(list(token_ids[start:start + max_length]))
        return chunks

    # Backward-compatible helpers used by earlier demo scripts/tests.
    def latlng_to_token(self, lat: float, lon: float) -> str:
        return self.h3_to_pseudo_octal(self.latlng_to_h3(lat, lon))

    def trajectory_to_tokens(self, trajectory: Sequence[Tuple[float, float]]) -> List[str]:
        fragments: List[str] = []
        for lat, lon in trajectory:
            pseudo_octal = self.latlng_to_token(lat, lon)
            fragments.extend(self.pseudo_octal_to_fragments(pseudo_octal))
        return fragments

    def encode(self, lat: float, lon: float) -> int:
        """
        .. deprecated::
            此方法已废弃。请使用 encode_cell_tokens() 或 encode_trajectory()。
            模型基于 16-token 序列，不支持单点编码。
        """
        import warnings
        warnings.warn(
            "encode() 已废弃。模型基于 16-token 序列，请使用 encode_cell_tokens() 或 encode_trajectory()",
            DeprecationWarning,
            stacklevel=2
        )
        return self.encode_cell_tokens(lat, lon)[0]

    def decode(self, token_id: int) -> Tuple[float, float]:
        """
        .. deprecated::
            此方法已废弃。请使用 decode_trajectory()。
            模型基于 16-token 序列，不支持单点解码。
        """
        import warnings
        warnings.warn(
            "decode() 已废弃。模型基于 16-token 序列，请使用 decode_trajectory()",
            DeprecationWarning,
            stacklevel=2
        )
        filler_digits = []
        for level in range(1, 16):
            digit = 0 if level <= self.resolution else 7
            filler_digits.append(self.pseudo_octal_to_token[f"L{level:02d}:{digit}"])
        decoded = self.decode_cell_token_ids([token_id] + filler_digits)
        return decoded.lat, decoded.lon
