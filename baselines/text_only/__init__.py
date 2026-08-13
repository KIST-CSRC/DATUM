from torch import Tensor, nn


class MeanPooledTextRegressor(nn.Module):
    """Procedural-text-only baseline for precomputed token embeddings."""
    def __init__(self, text_hidden_dim: int) -> None:
        super().__init__()
        self.head = nn.Linear(text_hidden_dim, 1)

    def forward(self, embeddings: Tensor, padding_mask: Tensor) -> Tensor:
        valid = (~padding_mask).unsqueeze(-1)
        pooled = (embeddings * valid).sum(1) / valid.sum(1).clamp_min(1)
        return self.head(pooled)
