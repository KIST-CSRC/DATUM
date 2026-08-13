from dataclasses import dataclass


@dataclass(frozen=True)
class DATUMConfig:
    """Default architecture used for the original OPT-FM configuration."""

    d_model: int = 256
    d_hidden: int = 512
    n_heads: int = 4
    dropout: float = 0.2
    inference_steps: int = 400
