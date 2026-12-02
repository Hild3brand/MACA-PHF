import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.models.basic_transformer.positional_encoding import SinusoidalPositionalEncoding
from backend.models.basic_transformer.transformer_block import TransformerBlock


class CATTEncoder(nn.Module):
    """Cognitive-Aware Transformer atas urutan interaksi dalam satu sesi.

    Attention = Softmax( QK^T / sqrt(d) + B_time + B_cog )
      B_time[b,h,i,j] = -lambda_h * |tau_i - tau_j|   (peluruhan menurut jarak waktu, per head)
      B_cog [b,h,i,j] = w_h^T h_j                     (bias per-key; di M4 diganti z_{t-1})
    use_time/use_cog = False -> Transformer standar (baseline "static").
    causal=True      -> interaksi ke-t hanya melihat interaksi <= t (setting online).
    """
    def __init__(self, d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1,
                 use_time=False, use_cog=False, causal=True, max_len=64):
        super().__init__()
        self.use_time, self.use_cog, self.causal = use_time, use_cog, causal
        self.pos = SinusoidalPositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        if use_time:  # softplus(raw) = 0.1 saat inisialisasi
            self.raw_lambda = nn.Parameter(torch.full((n_heads,), math.log(math.expm1(0.1))))
        if use_cog:
            self.cog_proj = nn.Linear(d_model, n_heads)

    def build_bias(self, h, tau):
        B, T, _ = h.shape
        bias = torch.zeros(1, 1, T, T, device=h.device)
        if self.causal:
            bias = bias + torch.triu(torch.full((T, T), -1e9, device=h.device), diagonal=1)[None, None]
        if self.use_time:
            dist = (tau[:, :, None] - tau[:, None, :]).abs()               # (B, T, T) menit
            lam = F.softplus(self.raw_lambda).view(1, -1, 1, 1)            # (1, H, 1, 1)
            bias = bias - lam * dist.unsqueeze(1)                          # (B, H, T, T)
        if self.use_cog:
            bias = bias + self.cog_proj(h).permute(0, 2, 1).unsqueeze(2)   # (B, H, 1, T)
        return bias

    def forward(self, h, tau):
        bias = self.build_bias(h, tau)
        x = self.drop(self.pos(h))
        attns = []
        for layer in self.layers:
            x, a = layer(x, None, bias)
            attns.append(a)
        return x, attns