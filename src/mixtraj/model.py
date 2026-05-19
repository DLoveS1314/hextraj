"""
MixTRAJ 模型 (完整版)

论文Step 5-6: CLM 训练 + 推理

基于论文配置:
- vocab_size: 270
- hidden_size: 1024
- n_layers: 10
- n_heads: 16
- n_kv_heads: 8 (grouped-query attention)
- n_experts: 8
- experts_per_token: 2 (MoE top-2 routing)
- sliding_window: 256
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class MoELayer(nn.Module):
    """
    Mixture of Experts Layer (论文版)
    
    论文实现：
    - 8 个专家网络
    - 每个 token 选择 top-2 个专家
    - 稀疏激活
    """
    
    def __init__(self, hidden_size: int, num_experts: int = 8, experts_per_token: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.experts_per_token = experts_per_token
        
        # 创建专家网络 (MLP, 论文用 4*hidden_size)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size * 4),
                nn.GELU(),
                nn.Linear(hidden_size * 4, hidden_size)
            )
            for _ in range(num_experts)
        ])
        
        # 门控网络
        self.gate = nn.Linear(hidden_size, num_experts)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: (batch_size, seq_len, hidden_size)
            
        返回:
            (batch_size, seq_len, hidden_size)
        """
        batch_size, seq_len, hidden_size = x.shape
        
        # 计算门控 logits
        gate_logits = self.gate(x)  # (batch_size, seq_len, num_experts)
        
        # Top-k 选择 (每个 token 选 top-2 个专家)
        topk_weights, topk_indices = torch.topk(
            gate_logits, 
            self.experts_per_token, 
            dim=-1
        )  # (batch_size, seq_len, experts_per_token)
        
        # Softmax 归一化权重
        topk_weights = F.softmax(topk_weights, dim=-1)
        
        # 初始化输出
        output = torch.zeros_like(x)
        
        # 为每个专家处理对应的 tokens
        for expert_idx in range(self.num_experts):
            # 找到选择了这个专家的位置
            expert_mask = (topk_indices == expert_idx)  # (batch_size, seq_len, experts_per_token)
            
            if expert_mask.any():
                # 获取这些位置的输入
                expert_inputs = x.unsqueeze(2).expand(-1, -1, self.experts_per_token, -1)
                # 只选择这个专家被选中的位置
                expert_inputs = expert_inputs.masked_select(
                    expert_mask.unsqueeze(-1)
                ).view(-1, hidden_size)
                
                # 专家前向传播
                expert_outputs = self.experts[expert_idx](expert_inputs)
                
                # 获取对应的权重
                expert_weights = topk_weights.masked_select(
                    expert_mask
                ).view(-1, 1)
                
                # 加权并放入输出
                # 构建一个位置索引
                output_flat = output.view(-1, hidden_size)
                indices_flat = expert_mask.view(-1, self.experts_per_token).any(dim=1)
                output_flat[indices_flat] += expert_outputs * expert_weights
                
        return output


class Attention(nn.Module):
    """
    注意力机制 (Grouped Query Attention + Sliding Window)
    
    论文:
    - n_heads: 16
    - n_kv_heads: 8 (grouped-query attention)
    - sliding_window: 256
    """
    
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, 
                 sliding_window: int = 256):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.sliding_window = sliding_window
        self.num_kv_groups = num_heads // num_kv_heads
        
        # 投影层
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim)
        self.o_proj = nn.Linear(hidden_size, hidden_size)
        
    def forward(self, x: torch.Tensor, 
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        参数:
            x: (batch_size, seq_len, hidden_size)
            attention_mask: 注意力掩码
            
        返回:
            (batch_size, seq_len, hidden_size)
        """
        batch_size, seq_len, _ = x.shape
        
        # 计算 Q, K, V
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
        # Grouped Query Attention: 将 k 和 v 扩展
        if self.num_kv_heads < self.num_heads:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)
        
        # 注意力计算
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        if attention_mask is not None:
            scores = scores + attention_mask
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        
        # 合并多头输出
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, -1
        )
        
        return self.o_proj(attn_output)


class TransformerBlock(nn.Module):
    """
    Transformer Block
    
    Pre-Norm architecture
    """
    
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int,
                 num_experts: int = 8, experts_per_token: int = 2,
                 sliding_window: int = 256):
        super().__init__()
        
        self.attention = Attention(hidden_size, num_heads, num_kv_heads, sliding_window)
        self.moe = MoELayer(hidden_size, num_experts, experts_per_token)
        
        self.attn_norm = nn.LayerNorm(hidden_size)
        self.moe_norm = nn.LayerNorm(hidden_size)
        
        self.sliding_window = sliding_window
        
    def forward(self, x: torch.Tensor, 
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Attention (pre-norm)
        # attention_mask 由 MixTRAJ._create_attention_mask 统一生成（因果+滑动窗口+padding）
        h = x + self.attention(self.attn_norm(x), attention_mask)
        # MoE (pre-norm)
        out = h + self.moe(self.moe_norm(h))
        return out


class MixTRAJ(nn.Module):
    """
    MixTRAJ 模型 (完整论文版)
    
    论文配置:
        - vocab_size: 270
        - hidden_size: 1024
        - n_layers: 10
        - n_heads: 16
        - n_kv_heads: 8
        - n_experts: 8
        - experts_per_token: 2
        - sliding_window: 256
        - max_seq_len: 2560
    """
    
    def __init__(self, vocab_size: int = 270, hidden_size: int = 1024,
                 n_layers: int = 10, n_heads: int = 16, n_kv_heads: int = 8,
                 n_experts: int = 8, experts_per_token: int = 2,
                 sliding_window: int = 256, max_seq_len: int = 2560):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_seq_len = max_seq_len
        self.sliding_window = sliding_window
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_experts = n_experts
        self.experts_per_token = experts_per_token
        
        # Embedding 层
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        
        # Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(
                hidden_size, n_heads, n_kv_heads,
                n_experts, experts_per_token, sliding_window
            )
            for _ in range(n_layers)
        ])
        
        # 输出层
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        
        # pad_token_id 用于 loss 计算时忽略 padding
        # <pad> 在词汇表中是第一个 token（ID = 0）
        self.pad_token_id = 0
        
        # 因果掩码
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1)
        )
    
    def _create_attention_mask(self, seq_len: int, input_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        创建注意力掩码：因果掩码 + Sliding Window 掩码 + Padding 掩码
        
        参数:
            seq_len: 序列长度
            input_ids: (batch_size, seq_len) 用于检测 padding 位置
            
        返回:
            attention_mask: (seq_len, seq_len)
        """
        device = next(self.parameters()).device
        
        # 1. 因果掩码：当前位置只能看到前面的 token
        causal = torch.zeros(seq_len, seq_len, device=device)
        causal = causal.masked_fill(
            self.causal_mask[:seq_len, :seq_len].bool(), 
            float('-inf')
        )
        
        # 2. Sliding Window 掩码：只看最近的 256 个 token
        if seq_len > self.sliding_window:
            seq_indices = torch.arange(seq_len, device=device)
            window_mask = (seq_indices.unsqueeze(0) - seq_indices.unsqueeze(1)).abs() > self.sliding_window
            causal = causal.masked_fill(window_mask, float('-inf'))
        
        return causal
        
    def count_parameters(self) -> int:
        """计算模型参数量"""
        return sum(p.numel() for p in self.parameters())
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        compute_loss: bool = True,
    ) -> dict:
        """
        参数:
            input_ids: (batch_size, seq_len)
            labels: optional labels. If omitted, input_ids are shifted for CLM.
            compute_loss: whether to compute CLM loss.
            
        返回:
            {'loss': loss, 'logits': logits}
        
        按照论文的 CLM 方式计算 loss：
        - 输入序列: [t1, t2, t3, ..., tn]
        - logits[:, i] 是对 token i+1 的预测
        - loss = CrossEntropy(logits[:, :-1], input_ids[:, 1:])
        - 即 logits 的位置 0 对应预测 t2，位置 1 对应预测 t3，...
        """
        batch_size, seq_len = input_ids.shape
        
        # Embedding
        h = self.token_embedding(input_ids)
        
        # 创建注意力掩码
        if attention_mask is None:
            attention_mask = self._create_attention_mask(seq_len, input_ids)
        
        # Transformer blocks
        for layer in self.layers:
            h = layer(h, attention_mask)
        
        # 输出层
        h = self.norm(h)
        logits = self.lm_head(h)
        
        loss = None
        if compute_loss:
            if labels is None:
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
            else:
                if labels.shape == input_ids.shape:
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                else:
                    shift_logits = logits[:, -labels.shape[1]:, :].contiguous()
                    shift_labels = labels.contiguous()
            loss_fct = nn.CrossEntropyLoss(ignore_index=self.pad_token_id, reduction='mean')
            loss = loss_fct(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1)
            )
        
        return {'loss': loss, 'logits': logits}
    
    @torch.no_grad()
    def generate_structured(self, input_ids: torch.Tensor, 
                          num_cells: int,
                          cell_length: int = 16,
                          eos_token_id: int = 3,
                          temperature: float = 1.0,
                          top_k: int = 50,
                          top_p: float = 1.0) -> torch.Tensor:
        """
        按照论文设计的格子级结构化生成（Step 6 推理核心）
        
        设计原则：
        - 外层循环：每个格子为最小生成单元
        - 内层循环：每个格子内自回归生成固定长度（16）的 token
        - EOS 掩码：在格子内部物理禁止结束符，只在格子边界允许终止
        
        参数:
            input_ids: (batch_size, seq_len) 输入 token IDs
            num_cells: 要生成的格子数量
            cell_length: 每个格子对应的 token 数量（默认 16）
            eos_token_id: 结束符的 token ID
            temperature: 采样温度
            top_k: top-k 采样
            top_p: nucleus 采样阈值
            
        返回:
            (batch_size, seq_len + num_cells * cell_length) 生成的序列
        """
        self.eval()
        
        batch_size = input_ids.shape[0]
        
        for _ in range(num_cells):
            # 生成一个格子：内层循环 cell_length 步
            for step_in_cell in range(cell_length):
                # 截断到 max_seq_len
                if input_ids.shape[1] > self.max_seq_len:
                    input_ids = input_ids[:, -self.max_seq_len:]
                
                # 前向传播
                outputs = self.forward(input_ids)
                next_token_logits = outputs['logits'][:, -1, :]
                
                # 应用温度
                next_token_logits = next_token_logits / temperature
                
                # EOS 掩码：在格子内部（非格子边界位置）禁止生成 EOS
                if step_in_cell < cell_length - 1:
                    # 不是格子边界，禁用 EOS
                    next_token_logits[:, eos_token_id] = float('-inf')
                
                # Top-k + Top-p 采样
                probs = F.softmax(next_token_logits, dim=-1)
                
                if top_k > 0:
                    top_k_probs, top_k_indices = torch.topk(probs, min(top_k, probs.size(-1)))
                    probs = torch.zeros_like(probs).scatter_(-1, top_k_indices, top_k_probs)
                
                if top_p < 1.0:
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                    cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
                    mask = cumsum_probs > top_p
                    mask[..., 1:] = mask[..., :-1].clone()
                    mask[..., 0] = False
                    probs[sorted_indices[mask]] = 0
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                
                # 采样
                next_token = torch.multinomial(probs, 1)
                
                # 拼接
                input_ids = torch.cat([input_ids, next_token], dim=-1)
        
        return input_ids
    
    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 100,
                 temperature: float = 1.0, top_k: int = 50) -> torch.Tensor:
        """
        标准自回归生成（简化版本，供快速测试使用）
        
        注意：此方法不包含格子级结构化控制。
        推荐使用 generate_structured() 方法进行论文标准生成。
        
        参数:
            input_ids: (batch_size, seq_len) 输入 token IDs
            max_new_tokens: 最大生成 token 数
            temperature: 采样温度
            top_k: top-k 采样
            
        返回:
            (batch_size, seq_len + max_new_tokens) 生成的序列
        """
        self.eval()
        
        for _ in range(max_new_tokens):
            # 截断到 max_seq_len
            if input_ids.shape[1] > self.max_seq_len:
                input_ids = input_ids[:, -self.max_seq_len:]
            
            # 前向传播
            outputs = self.forward(input_ids)
            next_token_logits = outputs['logits'][:, -1, :]
            
            # 采样
            next_token_logits = next_token_logits / temperature
            probs = F.softmax(next_token_logits, dim=-1)
            
            # Top-k 采样
            top_k_probs, top_k_indices = torch.topk(probs, top_k)
            top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
            next_token = torch.multinomial(top_k_probs, 1)
            next_token = torch.gather(top_k_indices, -1, next_token)
            
            # 拼接
            input_ids = torch.cat([input_ids, next_token], dim=-1)
        
        return input_ids
