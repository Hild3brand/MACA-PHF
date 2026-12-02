import math
import threading
import time

import torch
import torch.nn.functional as F

from backend.data.synthetic_bloom import BLOOM
from backend.data.synthetic_multimodal import N_STEPS, behavior_features, chart_features
from backend.data.tokenizer import Vocab
from backend.models.maca_phf.model_gated import MACAGatedModel

API_NAMES = {"text": "text", "chart": "visualization", "behavior": "behavior",
             "time": "time", "context": "context"}


def _n_color_categories(spec: dict) -> int:
    um = spec.get("usermeta") or {}
    if "n_color_categories" in um:
        return int(um["n_color_categories"])
    layers = spec.get("layer") or [spec]
    enc = layers[0].get("encoding", {})
    field = (enc.get("color") or {}).get("field")
    values = (spec.get("data") or {}).get("values")
    if field and isinstance(values, list):
        return max(1, len({str(v.get(field)) for v in values if isinstance(v, dict)}))
    return 2 if "color" in enc else 1   # asumsi bila tidak bisa dihitung


class LearnerStateService:
    """Inferensi streaming: satu interaksi per panggilan, state z_{t-1} disimpan per sesi."""
    def __init__(self, ckpt_path: str):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        if cfg["gate"] == "oracle":
            raise ValueError("checkpoint 'oracle' hanya diagnostik, tidak boleh dilayani lewat API")
        self.cfg = cfg
        self.vocab = Vocab()
        self.vocab.itos = list(ck["vocab_itos"])
        self.vocab.stoi = {t: i for i, t in enumerate(self.vocab.itos)}
        self.model = MACAGatedModel(
            len(self.vocab.itos), self.vocab.pad_id, modalities=tuple(cfg["modalities"]),
            gate=cfg["gate"], d_state=cfg["d_state"], max_tokens=cfg["max_tokens"],
            n_classes=cfg["n_classes"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.has_engagement = cfg["aux_affect"] > 0   # head afektif hanya bermakna bila dilatih
        self.sessions, self.lock = {}, threading.Lock()

    def reset(self, session_id: str) -> bool:
        with self.lock:
            return self.sessions.pop(session_id, None) is not None

    def _make_batch(self, text, spec, behavior, context, dt, elapsed, step):
        L = self.cfg["max_tokens"]
        ids = self.vocab.encode(text, L)
        input_ids = torch.full((1, 1, L), self.vocab.pad_id, dtype=torch.long)
        tok_mask = torch.zeros((1, 1, L), dtype=torch.bool)
        input_ids[0, 0, :len(ids)] = torch.tensor(ids)
        tok_mask[0, 0, :len(ids)] = True

        spec = dict(spec)
        usermeta = dict(spec.get("usermeta") or {})
        usermeta["n_color_categories"] = _n_color_categories(spec)
        spec["usermeta"] = usermeta

        time_feat = [math.log1p(dt) / 6, min(step / (N_STEPS - 1), 1.0), math.log1p(elapsed) / 8]
        return {
            "input_ids": input_ids, "tok_mask": tok_mask,
            "chart": torch.tensor(chart_features(spec), dtype=torch.float32).view(1, 1, -1),
            "behavior": torch.tensor(behavior_features(behavior), dtype=torch.float32).view(1, 1, -1),
            "time_feat": torch.tensor(time_feat, dtype=torch.float32).view(1, 1, -1),
            "topic": torch.tensor([context["topic"]]),
            "difficulty": torch.tensor([context["difficulty"]]),
            "task": torch.tensor([context["task"]]),
        }

    @torch.no_grad()
    def update(self, session_id, interaction_id, text, visualization, behavior, context,
               seconds_since_previous=None):
        with self.lock:
            s = self.sessions.setdefault(session_id, {
                "z": None, "step": 0, "elapsed": 0.0, "last_ts": None,
                "last_id": None, "last_out": None})
            if s["last_id"] == interaction_id and s["last_out"] is not None:
                return s["last_out"]          # idempoten: interaction_id yang sama tidak memajukan state

            now = time.time()
            if s["step"] == 0:
                dt = 0.0
            elif seconds_since_previous is not None:
                dt = float(seconds_since_previous)
            else:
                dt = now - s["last_ts"]
            elapsed = s["elapsed"] + dt

            batch = self._make_batch(text, visualization, behavior, context, dt, elapsed, s["step"])
            hs = self.model.encode_modalities(batch)
            H = torch.stack(hs, dim=2)                 # (1, 1, M, d)
            h, _ = self.model.fusion(hs)               # (1, 1, d)
            z_prev = s["z"] if s["z"] is not None else self.model.state.init_state(1, h.device)
            z, g = self.model.step(H[:, 0], h[:, 0], z_prev)
            out = self.model.phf(z)

            p_bloom = F.softmax(out["epistemic"], dim=-1)[0]
            knowledge = float((p_bloom * torch.arange(len(BLOOM))).sum() / (len(BLOOM) - 1))
            # label afektif sintetis: 1 = tidak terlibat, 0 = terlibat
            engagement = float(F.softmax(out["affective"], dim=-1)[0, 0]) if self.has_engagement else None
            gating = {API_NAMES[m]: round(float(g[0, i]), 4) for i, m in enumerate(self.model.modalities)}

            result = {
                "session_id": session_id,
                "interaction_id": interaction_id,
                "cognitive_state": {
                    "knowledge": round(knowledge, 4),
                    "engagement": None if engagement is None else round(engagement, 4),
                    "cognitive_load": None,   # belum ada label/proxy yang disepakati
                    "competence": None,       # belum ada label/proxy yang disepakati
                },
                "gating": gating,
                "meta": {"step_index": s["step"], "bloom": BLOOM[int(p_bloom.argmax())],
                         "gate_mode": self.cfg["gate"], "trained_on": "synthetic",
                         "scenario": self.cfg["scenario"]},
            }
            s.update(z=z, step=s["step"] + 1, elapsed=elapsed, last_ts=now,
                     last_id=interaction_id, last_out=result)
            return result