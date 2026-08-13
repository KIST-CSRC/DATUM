"""DATUM's default scientific-text encoder: MatSciBERT."""

from __future__ import annotations

from .huggingface import HuggingFaceTextEncoder


MATSCIBERT_MODEL_NAME = "m3rg-iitd/matscibert"


class MatSciBERTEncoder(HuggingFaceTextEncoder):
    """MatSciBERT encoder with DATUM's default token and batch limits."""

    def __init__(self, *, max_tokens: int = 256, batch_size: int = 16,
                 freeze: bool = True, device: str | None = None) -> None:
        super().__init__(MATSCIBERT_MODEL_NAME, max_tokens=max_tokens,
                         batch_size=batch_size, freeze=freeze, device=device)
