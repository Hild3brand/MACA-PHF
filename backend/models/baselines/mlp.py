import torch
import torch.nn as nn


class BoWMLP(nn.Module):
    """Baseline 0: bag-of-words -> MLP -> Bloom."""
    def __init__(self, vocab_size, n_classes=6, hidden=64, dropout=0.1, pad_id=0):
        super().__init__()
        self.v, self.pad_id = vocab_size, pad_id
        self.net = nn.Sequential(
            nn.Linear(vocab_size, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, input_ids, pad_mask, attn_bias=None):
        bow = torch.zeros(input_ids.size(0), self.v, device=input_ids.device)
        bow.scatter_add_(1, input_ids, pad_mask.float())
        return self.net(bow)