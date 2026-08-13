"""Numerical-condition-only Conditional Flow Matching baseline.

Extracted from the model portion of ``condition_only.py``. Data loading and
cross-validation remain outside this reusable module.
"""

import math
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class TimeEmbedding(nn.Module):
    def __init__(self, d_model: int, d_hidden: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.proj = nn.Sequential(nn.Linear(d_model, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_model))

    def forward(self, time: Tensor) -> Tensor:
        half = self.d_model // 2
        frequency = torch.exp(torch.linspace(math.log(1e-4), math.log(1.0), half, device=time.device))
        x = torch.cat((torch.sin(time[:, None] * frequency * 2 * math.pi), torch.cos(time[:, None] * frequency * 2 * math.pi)), -1)
        return self.proj(F.pad(x, (0, self.d_model - x.size(-1))))


class ConditionOnlyCFM(nn.Module):
    """Ablation baseline: numerical conditions plus CFM, without text attention."""
    def __init__(self, condition_dim: int, d_model: int = 256, d_hidden: int = 512, dropout: float = .2) -> None:
        super().__init__()
        self.condition_proj = nn.Sequential(nn.Linear(condition_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.value_proj = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.time_embedding = TimeEmbedding(d_model, d_hidden)
        self.head = nn.Sequential(nn.Linear(d_model * 3, d_hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_hidden, d_hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_hidden, 1))

    def forward(self, y_t: Tensor, time: Tensor, conditions: Tensor) -> Tensor:
        return self.head(torch.cat((self.condition_proj(conditions), self.value_proj(y_t), self.time_embedding(time)), -1))
