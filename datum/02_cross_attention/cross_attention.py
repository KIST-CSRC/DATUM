from torch import Tensor, nn
import torch


class CrossAttention(nn.Module):
    """Numerical/time state queries the fused paper-laboratory text memory."""
    def __init__(self, condition_dim: int, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.condition_proj = nn.Sequential(nn.Linear(condition_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.query_norm, self.memory_norm = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.key_proj, self.value_proj = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.attention = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=dropout)

    def forward(self, conditions: Tensor, state: Tensor, time_embedding: Tensor, memory: Tensor, memory_mask: Tensor) -> Tensor:
        query = self.query_norm(self.condition_proj(conditions) + state + time_embedding).unsqueeze(1)
        memory = self.memory_norm(memory)
        context = self.attention(query, self.key_proj(memory), self.value_proj(memory), key_padding_mask=memory_mask, need_weights=False)[0]
        return torch.nan_to_num(context).squeeze(1)
