import torch

from backend.models.maca_phf.cognitive_state import CognitiveStateUpdater
from backend.models.maca_phf.gating import AdaptiveModalityGating
from backend.models.maca_phf.model import MODALITIES, MACAModel
from backend.models.maca_phf.phf import PHFHeads


class MACAGatedModel(MACAModel):
    """Modality encoders -> (MCF sebagai h_t) -> loop per interaksi:
         g_t, h_AG = Gating(H_t, h_t, z_{t-1});  z_t = Update(h_AG, z_{t-1})
       -> PHF heads(z_T).   Tanpa CATT (z_t sudah menjadi mekanisme temporal).
    gate: "uniform" | "input" | "state" | "oracle" (oracle = diagnostik saja)
    """
    def __init__(self, vocab_size, pad_id, modalities=tuple(MODALITIES), gate="state",
                 d_state=32, d_model=64, n_heads=4, n_layers=2, d_ff=128,
                 dropout=0.1, n_classes=6, max_tokens=48, n_affect=2, reflective=False):
        super().__init__(vocab_size, pad_id, modalities=modalities, fusion="mcf", catt="none",
                         d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff,
                         dropout=dropout, n_classes=n_classes, max_tokens=max_tokens)
        del self.seq, self.head
        self.gating = AdaptiveModalityGating(d_model, d_state, len(self.modalities), gate)
        self.state = CognitiveStateUpdater(d_model, d_state)
        self.phf = PHFHeads(d_state, n_bloom=n_classes, n_affect=n_affect, reflective=reflective)

    def step(self, H_t, h_t, z_prev, cue=None):
        """Satu interaksi (dipakai juga untuk inferensi streaming di API).
        H_t: (B, M, d); h_t: (B, d); z_prev: (B, d_state) -> (z_t, gate)."""
        h_ag, g = self.gating(H_t, h_t, z_prev, cue)
        return self.state(h_ag, z_prev), g

    def forward(self, batch):
        hs = self.encode_modalities(batch)
        H = torch.stack(hs, dim=2)            # (B, T, M, d)
        h, _ = self.fusion(hs)                # (B, T, d)
        B, T = h.shape[:2]
        z = self.state.init_state(B, h.device)
        cue = batch.get("disengaged")         # hanya dipakai gate "oracle"
        gates = []
        for t in range(T):
            z, g = self.step(H[:, t], h[:, t], z, cue)
            gates.append(g)
        out = self.phf(z)
        aux = {"gamma": torch.stack(gates, dim=1), "state": z,
               "affect_logits": out["affective"]}
        if "reflective" in out:
            aux["reflective"] = out["reflective"]
        return out["epistemic"], aux