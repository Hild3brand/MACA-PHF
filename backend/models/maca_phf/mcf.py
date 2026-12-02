import torch
import torch.nn as nn


class ModalityFusion(nn.Module):
    """Multimodal Cognitive Fusion:  h_t = sum_m gamma_{t,m} * h_t^(m)

    mode="static": gamma = 1/M (tetap, tidak bergantung input)
    mode="mcf"   : gamma = softmax(W [h^(1) || ... || h^(M)] + b)  (per interaksi)
    """
    def __init__(self, d_model, n_modalities, mode="mcf"):
        super().__init__()
        assert mode in ("static", "mcf")
        self.mode, self.M = mode, n_modalities
        if mode == "mcf":
            self.score = nn.Linear(n_modalities * d_model, n_modalities)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, hs):
        H = torch.stack(hs, dim=2)  # (B, T, M, d)
        if self.mode == "static":
            gamma = torch.full(H.shape[:3], 1.0 / self.M, device=H.device)
        else:
            gamma = torch.softmax(self.score(H.flatten(2)), dim=-1)  # (B, T, M)
        h = (gamma.unsqueeze(-1) * H).sum(dim=2)
        return self.norm(h), gamma