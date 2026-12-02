import math
import torch.nn as nn
from .positional_encoding import SinusoidalPositionalEncoding
from .transformer_block import TransformerBlock


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=32, n_heads=4, n_layers=2, d_ff=128,
                 max_len=128, dropout=0.1, pad_id=0):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(self, input_ids, pad_mask, attn_bias=None):
        x = self.drop(self.pos(self.tok_emb(input_ids) * math.sqrt(self.d_model)))
        attns = []
        for layer in self.layers:
            x, a = layer(x, pad_mask, attn_bias)
            attns.append(a)
        return x, attns  # x: (B, T, d_model)