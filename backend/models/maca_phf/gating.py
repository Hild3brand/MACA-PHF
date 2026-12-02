import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveModalityGating(nn.Module):
    """g_t = softmax(W_g [h_t || z_{t-1}] + b_g);   h_AG = sum_m g_{t,m} * H_{t,m}

    mode:
      "uniform": g = 1/M tetap (kontrol)
      "input"  : g dari h_t saja
      "state"  : g dari [h_t || z_{t-1}]  (sesuai PDF)
      "oracle" : g dari [h_t || onehot(flag tidak-terlibat asli)]
                 DIAGNOSTIK batas atas saja, bukan model yang dilaporkan.
    """
    def __init__(self, d_model, d_state, n_modalities, mode="state"):
        super().__init__()
        assert mode in ("uniform", "input", "state", "oracle")
        self.mode, self.M = mode, n_modalities
        if mode != "uniform":
            extra = {"input": 0, "state": d_state, "oracle": 2}[mode]
            self.score = nn.Linear(d_model + extra, n_modalities)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, H, h, z_prev, cue=None):
        """H: (B, M, d); h: (B, d); z_prev: (B, d_state); cue: (B,) hanya untuk oracle."""
        if self.mode == "uniform":
            g = torch.full(H.shape[:2], 1.0 / self.M, device=H.device)
        else:
            if self.mode == "state":
                inp = torch.cat([h, z_prev], dim=-1)
            elif self.mode == "oracle":
                inp = torch.cat([h, F.one_hot(cue.long(), 2).float()], dim=-1)
            else:
                inp = h
            g = torch.softmax(self.score(inp), dim=-1)
        return self.norm((g.unsqueeze(-1) * H).sum(dim=1)), g