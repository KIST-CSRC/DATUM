from torch import Tensor, nn
import torch


class CoAttention(nn.Module):
    """Bidirectional paper-text ↔ laboratory-text token fusion."""
    def __init__(self, text_hidden_dim: int, d_model: int, d_hidden: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.proj, self.paper_norm, self.lab_norm = nn.Linear(text_hidden_dim, d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.paper_to_lab = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=dropout)
        self.lab_to_paper = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=dropout)
        self.paper_ff, self.lab_ff = self._ff(d_model, d_hidden, dropout), self._ff(d_model, d_hidden, dropout)
        self.paper_out, self.lab_out = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.paper_gate, self.lab_gate = nn.Parameter(torch.zeros(())), nn.Parameter(torch.zeros(()))

    @staticmethod
    def _ff(d_model: int, d_hidden: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(nn.Linear(d_model, d_hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_hidden, d_model))

    def forward(self, paper: Tensor, paper_mask: Tensor, lab: Tensor, lab_mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        paper, lab = self.paper_norm(self.proj(paper)), self.lab_norm(self.proj(lab))
        p_ctx = self.paper_to_lab(paper, lab, lab, key_padding_mask=lab_mask, need_weights=False)[0]
        l_ctx = self.lab_to_paper(lab, paper, paper, key_padding_mask=paper_mask, need_weights=False)[0]
        paper = self.paper_out(paper + torch.sigmoid(self.paper_gate) * torch.nan_to_num(self.dropout(p_ctx)))
        lab = self.lab_out(lab + torch.sigmoid(self.lab_gate) * torch.nan_to_num(self.dropout(l_ctx)))
        paper, lab = self.paper_out(paper + self.paper_ff(paper)), self.lab_out(lab + self.lab_ff(lab))
        return torch.cat((paper, lab), dim=1), torch.cat((paper_mask, lab_mask), dim=1), torch.cat((paper, lab), dim=1)
