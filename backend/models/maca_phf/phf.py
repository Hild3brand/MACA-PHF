import torch
import torch.nn as nn


class PHFHeads(nn.Module):
    """Head di atas cognitive state z_t.
      epistemic : level Bloom (n_bloom kelas)
      affective : engagement (n_affect kelas; data sintetis = 2: terlibat / tidak)
      reflective: skor 0..1 (opsional; data sintetis belum punya label -> tidak dilatih)
    """
    def __init__(self, d_state, n_bloom=6, n_affect=2, reflective=False):
        super().__init__()
        self.epistemic = nn.Linear(d_state, n_bloom)
        self.affective = nn.Linear(d_state, n_affect)
        self.reflective = nn.Linear(d_state, 1) if reflective else None

    def forward(self, z):
        out = {"epistemic": self.epistemic(z), "affective": self.affective(z)}
        if self.reflective is not None:
            out["reflective"] = torch.sigmoid(self.reflective(z)).squeeze(-1)
        return out