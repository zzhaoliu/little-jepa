"""LeWM's predictor, ported for E53 (2026-12-08). Source: github.com/lucas-maes/le-wm, module.py and jepa.py (MIT License,
Copyright (c) 2026 Lucas Maes), config/train/model/lewm.yaml. Same maths, renamed only where noted; no training code.

  action encoder  Embedder: Conv1d(k=1) on each move, then Linear -> SiLU -> Linear to D            (module.Embedder)
  predictor       ARPredictor: learned position embedding, then a causal transformer of AdaLN-zero blocks: each block's
                  LayerNorms are shifted and scaled, and its two branches gated, by numbers computed from the ACTION
                  embedding (the action modulates the computation; it is not concatenated). depth 6, 16 heads of 64,
                  MLP 2048, dropout 0.1                                                           (module.ARPredictor)
  pred_proj       MLP Linear -> BatchNorm1d -> GELU -> Linear on each output                      (module.MLP)
Use: z (B, T, D) and moves (B, T, 2) -> z^ (B, T, D), where z^[:, t] predicts z[:, t + 1] (causal: position t sees 0..t).
"""
import torch
from torch import nn
import torch.nn.functional as F


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner = dim_head * heads
        self.heads, self.dropout = heads, dropout
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout)) if not (heads == 1 and dim_head == dim) else nn.Identity()

    def forward(self, x, causal=True):
        x = self.norm(x)
        B, T, _ = x.shape
        q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2) for t in self.to_qkv(x).chunk(3, dim=-1))
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=causal)
        return self.to_out(out.transpose(1, 2).reshape(B, T, -1))


class ConditionalBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning (the modulation starts at zero: each block starts as identity)."""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0); nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        s1, g1, a1, s2, g2, a2 = self.adaLN_modulation(c).chunk(6, dim=-1)   # shift, scale, gate (x2)
        x = x + a1 * self.attn(modulate(self.norm1(x), s1, g1))
        return x + a2 * self.mlp(modulate(self.norm2(x), s2, g2))


class Embedder(nn.Module):
    def __init__(self, input_dim=2, smoothed_dim=None, emb_dim=16, mlp_scale=4):
        super().__init__()
        smoothed_dim = smoothed_dim or input_dim                  # LeWM's default: smoothed_dim = input_dim (config gives input_dim only)
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(nn.Linear(smoothed_dim, mlp_scale * emb_dim), nn.SiLU(), nn.Linear(mlp_scale * emb_dim, emb_dim))

    def forward(self, x):
        return self.embed(self.patch_embed(x.float().permute(0, 2, 1)).permute(0, 2, 1))


class ARPredictor(nn.Module):
    def __init__(self, num_frames=3, D=16, depth=6, heads=16, mlp_dim=2048, dim_head=64, dropout=0.1):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, D))
        self.layers = nn.ModuleList([ConditionalBlock(D, heads, dim_head, mlp_dim, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(D)                               # input_dim == hidden_dim == output_dim: no projections

    def forward(self, x, c):
        x = x + self.pos_embedding[:, :x.size(1)]
        for b in self.layers:
            x = b(x, c)
        return self.norm(x)


class LeWMPredictor(nn.Module):
    """action encoder + ARPredictor + pred_proj, as LeWM's JEPA.predict: (z (B, T, D), moves (B, T, 2)) -> z^ (B, T, D)."""

    def __init__(self, D=16, num_frames=3, action_dim=2):
        super().__init__()
        self.action_encoder = Embedder(input_dim=action_dim, emb_dim=D)
        self.predictor = ARPredictor(num_frames=num_frames, D=D)
        self.pred_proj = nn.Sequential(nn.Linear(D, 2048), nn.BatchNorm1d(2048), nn.GELU(), nn.Linear(2048, D))

    def forward(self, z, moves):
        B, T, D = z.shape
        return self.pred_proj(self.predictor(z, self.action_encoder(moves)).reshape(B * T, D)).view(B, T, D)


class LeWMSIGReg(nn.Module):
    """LeWM's SIGReg (module.SIGReg), ported for the E53 cheap half. Differs from ours (jepa/models/sigreg.py): knots 0..3
    (ours 0.2..4), the statistic is multiplied by the batch size N, computed per time step over the batch, then averaged over
    directions and time; 1024 directions; used with weight 0.09. proj: (T, B, D) -> scalar."""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32); dt = 3 / (knots - 1)
        w = torch.full((knots,), 2 * dt, dtype=torch.float32); w[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t); self.register_buffer("phi", window); self.register_buffer("weights", w * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        return ((err @ self.weights) * proj.size(-2)).mean()
