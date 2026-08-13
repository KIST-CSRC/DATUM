"""DATUM assembly: Co-Attention → Cross-Attention → Conditional Flow Matching."""

from __future__ import annotations

from importlib import import_module
import torch
from torch import Tensor, nn

from ..configs.default import DATUMConfig

CoAttention = import_module(".01_coattention", __package__).CoAttention
CrossAttention = import_module(".02_cross_attention", __package__).CrossAttention
ConditionalFlowMatching = import_module(".03_cfm", __package__).ConditionalFlowMatching


class DATUM(nn.Module):
    """Dual-Attention Transformer for Unified Flow Matching (DATUM)."""
    def __init__(self, condition_dim: int, text_hidden_dim: int, config: DATUMConfig = DATUMConfig()) -> None:
        super().__init__()
        self.config = config
        self.coattention = CoAttention(text_hidden_dim, config.d_model, config.d_hidden, config.n_heads, config.dropout)
        self.cross_attention = CrossAttention(condition_dim, config.d_model, config.n_heads, config.dropout)
        self.cfm = ConditionalFlowMatching(config.d_model, config.d_hidden, config.dropout)

    def forward(self, y_t: Tensor, time: Tensor, conditions: Tensor, paper_embeddings: Tensor, paper_mask: Tensor, lab_embeddings: Tensor, lab_mask: Tensor) -> Tensor:
        memory, memory_mask, _ = self.coattention(paper_embeddings, paper_mask, lab_embeddings, lab_mask)
        value_state, time_state = self.cfm.value_proj(y_t), self.cfm.time_embedding(time)
        context = self.cross_attention(conditions, value_state, time_state, memory, memory_mask)
        return self.cfm.velocity_head(torch.cat((context, value_state, time_state), -1))

    @torch.no_grad()
    def sample(self, y0: Tensor, conditions: Tensor, paper_embeddings: Tensor, paper_mask: Tensor, lab_embeddings: Tensor, lab_mask: Tensor, *, steps: int | None = None) -> Tensor:
        """RK4 integration from paper value ``y0`` to predicted laboratory value."""
        steps = steps or self.config.inference_steps
        y, h, batch = y0.clone(), 1 / steps, y0.size(0)
        def v(value: Tensor, t: float) -> Tensor:
            return self(value, torch.full((batch,), t, device=value.device), conditions, paper_embeddings, paper_mask, lab_embeddings, lab_mask)
        for index in range(steps):
            t = index / steps; k1 = v(y, t); k2 = v(y + h * k1 / 2, t + h / 2)
            k3 = v(y + h * k2 / 2, t + h / 2); k4 = v(y + h * k3, t + h)
            y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return y
