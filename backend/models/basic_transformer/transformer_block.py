import torch.nn as nn
from .attention import MultiHeadSelfAttention


class TransformerBlock(nn.Module):
    """H' = LN(H + Attn(H));  H_out = LN(H' + FFN(H'))  (post-LN, sesuai PDF)."""
    def __init__(self, d_model=32, n_heads=4, d_ff=128, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask=None, attn_bias=None):
        a, attn = self.attn(x, pad_mask, attn_bias)
        x = self.ln1(x + self.drop(a))
        x = self.ln2(x + self.drop(self.ffn(x)))
        return x, attn