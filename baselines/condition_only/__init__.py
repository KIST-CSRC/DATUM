from torch import nn


def make_condition_mlp(input_dim: int, hidden_dim: int = 256) -> nn.Module:
    """Numerical-condition-only neural baseline."""
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
