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
        frequencies = torch.exp(torch.linspace(math.log(1e-4), math.log(1.), half, device=time.device))
        values = torch.cat((torch.sin(time[:, None] * frequencies * 2 * math.pi), torch.cos(time[:, None] * frequencies * 2 * math.pi)), -1)
        return self.proj(F.pad(values, (0, self.d_model - values.size(-1))))


class ConditionalFlowMatching(nn.Module):
    """Velocity head plus RK4 integration for conditional flow matching."""
    def __init__(self, d_model: int, d_hidden: int, dropout: float) -> None:
        super().__init__()
        self.value_proj = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.time_embedding = TimeEmbedding(d_model, d_hidden)
        self.velocity_head = nn.Sequential(nn.Linear(d_model * 3, d_hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_hidden, d_hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_hidden, 1))

    def velocity(self, context: Tensor, y_t: Tensor, time: Tensor) -> Tensor:
        value, timing = self.value_proj(y_t), self.time_embedding(time)
        return self.velocity_head(torch.cat((context, value, timing), -1))
