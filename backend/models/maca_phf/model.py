import torch.nn as nn

from backend.data.synthetic_multimodal import BEHAV_DIM, CHART_DIM, TIME_DIM
from backend.models.maca_phf.catt import CATTEncoder
from backend.models.maca_phf.encoders import ContextEncoder, FeatureEncoder, TextEncoder
from backend.models.maca_phf.mcf import ModalityFusion

MODALITIES = ["text", "chart", "behavior", "time", "context"]
IN_DIMS = {"chart": CHART_DIM, "behavior": BEHAV_DIM, "time": TIME_DIM}


class MACAModel(nn.Module):
    """Modality encoders -> MCF -> CATT -> klasifikasi Bloom dari interaksi terakhir.

    fusion : "static" | "mcf"
    catt   : "none" | "time" | "cog" | "both"
    """
    def __init__(self, vocab_size, pad_id, modalities=tuple(MODALITIES), fusion="mcf",
                 catt="none", d_model=64, n_heads=4, n_layers=2, d_ff=128,
                 dropout=0.1, n_classes=6, max_tokens=48):
        super().__init__()
        unknown = set(modalities) - set(MODALITIES)
        assert not unknown, f"modality tidak dikenal: {unknown}"
        self.modalities = [m for m in MODALITIES if m in modalities]  # urutan kanonik
        enc = {}
        for m in self.modalities:
            if m == "text":
                enc[m] = TextEncoder(vocab_size, pad_id, d_model, n_heads, n_layers, d_ff, max_tokens, dropout)
            elif m == "context":
                enc[m] = ContextEncoder(d_model)
            else:
                enc[m] = FeatureEncoder(IN_DIMS[m], d_model, dropout)
        self.enc = nn.ModuleDict(enc)
        self.fusion = ModalityFusion(d_model, len(self.modalities), fusion)
        self.seq = CATTEncoder(d_model, n_heads, n_layers, d_ff, dropout,
                               use_time=catt in ("time", "both"),
                               use_cog=catt in ("cog", "both"))
        self.head = nn.Linear(d_model, n_classes)

    def encode_modalities(self, batch):
        """-> list of (B, T, d), satu per modality (urutan = self.modalities)."""
        T = batch["chart"].shape[1]
        hs = []
        for m in self.modalities:
            if m == "text":
                hs.append(self.enc[m](batch["input_ids"], batch["tok_mask"]))
            elif m == "context":
                c = self.enc[m](batch["topic"], batch["difficulty"], batch["task"])
                hs.append(c.unsqueeze(1).expand(-1, T, -1))
            else:
                key = "time_feat" if m == "time" else m
                hs.append(self.enc[m](batch[key]))
        return hs

    def forward(self, batch):
        h, gamma = self.fusion(self.encode_modalities(batch))   # (B, T, d), (B, T, M)
        x, attns = self.seq(h, batch["tau"])
        logits = self.head(x[:, -1])                            # interaksi terakhir
        return logits, {"gamma": gamma, "attn": attns}