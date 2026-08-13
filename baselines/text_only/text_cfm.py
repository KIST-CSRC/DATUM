"""Procedural-text-only CFM baseline extracted from ``text_only.py``."""

from importlib import import_module
import torch
from torch import Tensor, nn

TimeEmbedding = import_module("...datum.03_cfm.cfm", __package__).TimeEmbedding


class TextOnlyCFM(nn.Module):
    """Text-memory CFM without numerical conditions or Co-Attention."""
    def __init__(self, text_hidden_dim: int, d_model: int = 256, d_hidden: int = 512, n_heads: int = 4, dropout: float = .2) -> None:
        super().__init__()
        self.value_proj = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.time_embedding = TimeEmbedding(d_model, d_hidden)
        self.text_proj, self.memory_norm, self.query_norm = nn.Linear(text_hidden_dim, d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.key_proj, self.value_token_proj = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.attention = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(d_model * 3, d_hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_hidden, 1))

    def forward(self, y_t: Tensor, time: Tensor, paper_embeddings: Tensor, paper_mask: Tensor, lab_embeddings: Tensor, lab_mask: Tensor) -> Tensor:
        value, timing = self.value_proj(y_t), self.time_embedding(time)
        query = self.query_norm(value + timing).unsqueeze(1)
        memory = self.memory_norm(torch.cat((self.text_proj(paper_embeddings), self.text_proj(lab_embeddings)), 1))
        mask = torch.cat((paper_mask, lab_mask), 1)
        context = self.attention(query, self.key_proj(memory), self.value_token_proj(memory), key_padding_mask=mask, need_weights=False)[0]
        return self.head(torch.cat((torch.nan_to_num(context).squeeze(1), value, timing), -1))
