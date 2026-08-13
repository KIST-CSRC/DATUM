"""Shared wrapper for MatSciBERT, SciBERT, Gemma-3, Galactica, and OPT."""

from __future__ import annotations

import os
from typing import Sequence

import torch
from torch import Tensor
from transformers import AutoModel, AutoTokenizer


class HuggingFaceTextEncoder:
    """Frozen token encoder; select any Hugging Face model through ``model_name``."""

    def __init__(self, model_name: str, *, max_tokens: int = 256, batch_size: int = 16,
                 freeze: bool = True, device: str | torch.device | None = None) -> None:
        self.max_tokens, self.batch_size = max_tokens, batch_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(model_name, token=token).to(self.device).eval()
        if freeze:
            for parameter in self.model.parameters():
                parameter.requires_grad = False

    @torch.no_grad()
    def encode(self, texts: Sequence[str]) -> tuple[list[Tensor], list[Tensor]]:
        """Return unpadded embeddings and masks (all-False because padding is removed)."""
        embeddings, masks = [], []
        for start in range(0, len(texts), self.batch_size):
            encoded = self.tokenizer(list(texts[start:start + self.batch_size]), padding=True, truncation=True,
                                     max_length=self.max_tokens, return_tensors="pt")
            encoded = {name: value.to(self.device) for name, value in encoded.items()}
            hidden = self.model(**encoded).last_hidden_state
            for row, length in enumerate(encoded["attention_mask"].sum(dim=1).tolist()):
                length = max(1, int(length))
                embeddings.append(hidden[row, :length].detach().cpu())
                masks.append(torch.zeros(length, dtype=torch.bool))
        return embeddings, masks
