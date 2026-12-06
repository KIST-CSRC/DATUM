"""Networks, loss and ODE solver.

The model is a conditional flow-matching (CFM) regressor. A scalar state y starts at y0 (the LSPR peak
reported in the paper, or a kernel estimate of the in-house peak) and is transported to y1 (the peak measured
in the in-house lab) by integrating a learned velocity field v(y, t | conditions, text) from t = 0 to t = 1.

  CoAttnCondFlowNet   text co-attention (methods text <-> laboratory text) followed by cross-attention
                      with the query [conditions, y, t]
  EnsembleFlowNet     the same, plus cross-attention over the training recipes (a memory of their
                      conditions and observed shifts)

All quantities are in standardised units: (wavelength - mu) / sd, with mu and sd taken from the training rows.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, din, dout, hidden, p):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(din, hidden), nn.SiLU(), nn.Dropout(p),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(p),
            nn.Linear(hidden, dout),
        )

    def forward(self, x):
        return self.net(x)


class TimeEmbedding(nn.Module):
    """Sinusoidal embedding of the flow time t in [0, 1], followed by a small MLP."""

    def __init__(self, d_model, d_hidden):
        super().__init__()
        self.dim = d_model
        self.proj = nn.Sequential(nn.Linear(d_model, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_model))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(torch.linspace(math.log(1e-4), math.log(1.0), steps=half, device=t.device))
        args = t[:, None] * freqs[None, :] * 2.0 * math.pi
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.size(-1) < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.size(-1)))
        return self.proj(emb)


class CoAttentionFusion(nn.Module):
    """Bidirectional attention between the two token sequences, each with a gated residual and a feed-forward block."""

    def __init__(self, txt_hidden, d_model, n_head, d_hidden, dropout):
        super().__init__()
        self.in_proj = nn.Linear(txt_hidden, d_model)
        self.norm_p = nn.LayerNorm(d_model)
        self.norm_l = nn.LayerNorm(d_model)
        self.mha_p2l = nn.MultiheadAttention(d_model, n_head, batch_first=True, dropout=dropout)
        self.mha_l2p = nn.MultiheadAttention(d_model, n_head, batch_first=True, dropout=dropout)
        self.ff_p = nn.Sequential(nn.Linear(d_model, d_hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_hidden, d_model))
        self.ff_l = nn.Sequential(nn.Linear(d_model, d_hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_hidden, d_model))
        self.post_norm_p = nn.LayerNorm(d_model)
        self.post_norm_l = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.gp = nn.Parameter(torch.tensor(0.0))
        self.gl = nn.Parameter(torch.tensor(0.0))

    def forward(self, p_tok, p_mask, l_tok, l_mask):
        P = self.norm_p(self.in_proj(p_tok))
        L = self.norm_l(self.in_proj(l_tok))
        P_ctx, _ = self.mha_p2l(P, L, L, key_padding_mask=l_mask, need_weights=False)
        P_res = P + torch.sigmoid(self.gp) * self.drop(P_ctx)
        P_f = self.post_norm_p(P_res + self.ff_p(P_res))
        L_ctx, _ = self.mha_l2p(L, P, P, key_padding_mask=p_mask, need_weights=False)
        L_res = L + torch.sigmoid(self.gl) * self.drop(L_ctx)
        L_f = self.post_norm_l(L_res + self.ff_l(L_res))
        return P, L, P_f, L_f


class CoAttnCondFlowNet(nn.Module):
    """Velocity field v(y_t, t | x, text). `architecture: base` in the configs."""

    def __init__(self, x_dim, d_model, n_head, d_hidden, txt_hidden, dropout, attention_dropout):
        super().__init__()
        self.x_proj = nn.Sequential(nn.Linear(x_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.time_emb = TimeEmbedding(d_model, d_hidden)
        self.y_proj = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.coatt = CoAttentionFusion(txt_hidden, d_model, n_head, d_hidden, attention_dropout)
        self.k_norm = nn.LayerNorm(d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.q_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True, dropout=attention_dropout)
        self.out = MLP(d_model * 3, 1, d_hidden, dropout)

    def keys(self, batch):
        """Everything that does not depend on (y, t): condition embedding and the text keys/values of the cross-attention."""
        x_emb = self.x_proj(batch["X"])
        P, L, P_f, L_f = self.coatt(batch["p_emb"], batch["p_msk"], batch["l_emb"], batch["l_msk"])
        K = self.k_norm(torch.cat([P + P_f, L + L_f], dim=1))
        return {"x_emb": x_emb, "k": self.k_proj(K), "v": self.v_proj(K), "pad": torch.cat([batch["p_msk"], batch["l_msk"]], dim=1)}

    def context(self, batch):
        """Used by the ODE solver: the (y, t)-independent part is computed once per batch instead of at every step."""
        return self.keys(batch)

    def _attend(self, y_t, t, batch, ctx):
        y_emb = self.y_proj(y_t)
        t_emb = self.time_emb(t)
        c = self.keys(batch) if ctx is None else ctx
        q = self.q_norm(c["x_emb"] + y_emb + t_emb).unsqueeze(1)
        h, _ = self.attn(q, c["k"], c["v"], key_padding_mask=c["pad"], need_weights=True, average_attn_weights=False)
        return h.squeeze(1), y_emb, t_emb

    def forward(self, y_t, t, batch, ctx=None):
        h, y_emb, t_emb = self._attend(y_t, t, batch, ctx)
        return self.out(torch.cat([h, y_emb, t_emb], dim=-1))


class EnsembleFlowNet(CoAttnCondFlowNet):
    """Adds cross-attention over the training recipes. `architecture: ensemble` in the configs.

    The query recipe attends to every training recipe with a learned similarity on the condition vector.
    The value of a training recipe is an embedding of its observed shift (y1 - y0) plus a learned function of
    the key difference. During training a recipe is not allowed to attend to itself.
    """

    def __init__(self, x_dim, d_model, n_head, d_hidden, txt_hidden, dropout, attention_dropout):
        super().__init__(x_dim, d_model, n_head, d_hidden, txt_hidden, dropout, attention_dropout)
        d = d_model
        self.r_enc = nn.Sequential(nn.Linear(x_dim, d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.r_norm = nn.LayerNorm(d)
        self.r_key = nn.Linear(d, d, bias=False)
        self.r_lab = nn.Linear(1, d)
        self.r_T = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d, bias=False))
        self.r_drop = nn.Dropout(dropout)
        self.r_out_norm = nn.LayerNorm(d)
        self.out = MLP(d * 4, 1, d_hidden, dropout)
        self.mem_x = self.mem_y = self.self_pos = None

    def set_memory(self, x, shift):
        """x: [n_train, x_dim] standardised conditions, shift: [n_train] standardised (y1 - y0)."""
        self.mem_x, self.mem_y = x.float(), shift.float().reshape(-1, 1)

    def attend_recipes(self, x):
        h, hm = self.r_norm(self.r_enc(x)), self.r_norm(self.r_enc(self.mem_x))
        k, km = self.r_key(h), self.r_key(hm)
        sim = -(k.pow(2).sum(1, keepdim=True) - 2 * k @ km.T + km.pow(2).sum(1)[None])
        if self.training and self.self_pos is not None:
            sim = sim.clone()
            sim[torch.arange(len(x)), self.self_pos] = -1e9
        w = self.r_drop(torch.softmax(sim, 1))
        val = self.r_lab(self.mem_y)[None] + self.r_T(k[:, None] - km[None])
        return self.r_out_norm(h + (w[..., None] * val).sum(1))

    def context(self, batch):
        c = self.keys(batch)
        c["recipes"] = self.attend_recipes(batch["X"])
        return c

    def forward(self, y_t, t, batch, ctx=None):
        h, y_emb, t_emb = self._attend(y_t, t, batch, ctx)
        r = self.attend_recipes(batch["X"]) if ctx is None else ctx["recipes"]
        return self.out(torch.cat([h, r, y_emb, t_emb], dim=-1))


def build_network(member, cfg, x_dim):
    kw = dict(x_dim=x_dim, d_model=int(member["d_model"]), n_head=int(cfg["model"]["n_head"]), d_hidden=int(member["d_hidden"]),
              txt_hidden=int(cfg["text_encoder"]["hidden_size"]), dropout=float(cfg["model"]["dropout"]),
              attention_dropout=float(cfg["model"]["attention_dropout"]))
    if member["architecture"] == "base":
        return CoAttnCondFlowNet(**kw)
    assert member["architecture"] == "ensemble", member["architecture"]
    return EnsembleFlowNet(**kw)


def cfm_loss(net, batch, loss_cfg, mu, sd):
    """Flow-matching loss on the straight path y_t = (1 - t) y0 + t y1 with target velocity y1 - y0."""
    B = batch["X"].size(0)
    t = torch.rand(B, device=batch["X"].device)
    y0, y1 = batch["y0"], batch["y1"]
    y_t = (1 - t).unsqueeze(-1) * y0 + t.unsqueeze(-1) * y1
    v_star = y1 - y0
    v_hat = net(y_t, t, batch)
    with torch.no_grad():
        n_protocol = (~batch["l_msk"]).sum(dim=1).float()
        w = torch.ones(B, device=v_hat.device)
        w = w + loss_cfg["protocol_text_weight"] * (n_protocol > 0).float()
        w = w + loss_cfg["protocol_length_weight"] * torch.clamp(n_protocol / loss_cfg["protocol_length_norm"], 0.0, 1.0)
        w = w * (1.0 + loss_cfg["moderate_shift_weight"] * (1.0 - torch.tanh(v_star.abs().squeeze(-1))))
        y1_nm = batch["y1"].squeeze(-1) * sd + mu
        w = w * (1.0 + loss_cfg["high_lambda_weight"] * (y1_nm >= loss_cfg["high_lambda_threshold_nm"]).float())
    per = F.smooth_l1_loss(v_hat, v_star, beta=loss_cfg["huber_beta"], reduction="none").squeeze(-1)
    return (w * per).mean()


@torch.no_grad()
def integrate(net, batch, n_steps):
    """Fourth-order Runge-Kutta integration of dy/dt = v(y, t) from t = 0 (y0) to t = 1."""
    B = batch["X"].size(0)
    dev = batch["X"].device
    ctx = net.context(batch)
    y = batch["y0"].clone()
    h = 1.0 / n_steps
    for i in range(n_steps):
        t0 = torch.full((B,), i / n_steps, device=dev)
        t1 = torch.full((B,), (i + 0.5) / n_steps, device=dev)
        t2 = torch.full((B,), (i + 1.0) / n_steps, device=dev)
        k1 = net(y, t0, batch, ctx)
        k2 = net(y + 0.5 * h * k1, t1, batch, ctx)
        k3 = net(y + 0.5 * h * k2, t1, batch, ctx)
        k4 = net(y + h * k3, t2, batch, ctx)
        y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return y
