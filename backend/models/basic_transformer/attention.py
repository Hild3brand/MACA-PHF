import math
import torch
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    """Scaled dot-product MHSA.
    attn_bias: tensor yang bisa di-broadcast ke (B, H, T, T), ditambahkan ke logit
               sebelum softmax. Slot ini nanti dipakai CATT (B_time + B_cog).
    pad_mask : (B, T) bool, True = token valid.
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model harus habis dibagi n_heads"
        self.h, self.dk = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def _split(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dk).transpose(1, 2)  # (B, H, T, dk)

    def forward(self, x, pad_mask=None, attn_bias=None):
        q, k, v = self._split(self.w_q(x)), self._split(self.w_k(x)), self._split(self.w_v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)  # (B, H, T, T)
        if attn_bias is not None:
            scores = scores + attn_bias
        if pad_mask is not None:
            scores = scores.masked_fill(~pad_mask[:, None, None, :], float("-inf"))
        attn = self.drop(torch.softmax(scores, dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(x.size(0), x.size(1), -1)
        return self.w_o(out), attn