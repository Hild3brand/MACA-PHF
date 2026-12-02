import math
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from backend.data.synthetic_bloom import BLOOM, N_TEMPLATES, _build_text

N_STEPS = 6
MARKS = ["bar", "line", "arc", "point", "rect", "area"]
N_TOPICS, N_DIFFICULTIES, N_TASKS = 6, 3, 3
CHART_DIM, BEHAV_DIM, TIME_DIM = 13, 6, 3  # behavior: 5 fitur lama + idle_ratio

# Seberapa kuat tiap modality membawa bukti level Bloom (indeks 0..5)
P_TITLE = [.10, .30, .50, .70, .80, .90]
P_AXIS = [.10, .30, .50, .70, .85, .95]
P_ANNOT = [.00, .05, .15, .40, .60, .80]
P_RULE = [.00, .00, .00, .10, .20, .40]
MEAN_COLORS = [8, 7, 5, 4, 3, 3]
HINTS = [3.0, 2.5, 1.8, 1.2, 0.8, 0.5]
REVS = [0.5, 1.0, 2.0, 3.0, 3.5, 2.5]
LOG_TIME = [math.log(x) for x in (60, 90, 150, 220, 260, 300)]
CLICKS = [10, 15, 25, 35, 40, 45]
TYPE_CHG = [0.0, 0.3, 0.8, 1.2, 1.5, 1.0]

P_TEXT_NOISE = 0.35   # teks memakai level tetangga (+-1)
P_CORRUPT = 0.20      # skenario "base": tiap modality korup 20% (acak)

# Skenario "cue": keandalan modality bergantung pada keadaan laten sesi.
P_DISENGAGED = 0.40
IDLE_MEAN = {True: 0.65, False: 0.35}   # sinyal bising, hanya petunjuk tidak langsung
IDLE_STD = 0.35
CORRUPT_CUE = {
    True:  {"text": 0.75, "chart": 0.05, "behavior": 0.20},   # tidak terlibat
    False: {"text": 0.05, "chart": 0.40, "behavior": 0.20},   # terlibat
}


def _clip(v, lo=0, hi=5):
    return max(lo, min(hi, v))


# ----------------------------- fitur per modality -----------------------------
def _mark_type(m):
    return m.get("type", "") if isinstance(m, dict) else str(m)


def chart_features(spec: dict):
    """Vega-Lite spec -> vektor fitur (dim 13). Dipakai juga oleh API nanti."""
    layers = spec.get("layer") or [spec]
    main = layers[0]
    mark = _mark_type(main.get("mark", "bar"))
    enc = main.get("encoding", {})
    onehot = [1.0 if mark == m else 0.0 for m in MARKS]
    n_colors = spec.get("usermeta", {}).get("n_color_categories", 1)
    has_title = float("title" in spec)
    has_axis = float(bool(enc.get("x", {}).get("title")) and bool(enc.get("y", {}).get("title")))
    has_annot = float(any(_mark_type(l.get("mark", "")) == "text" for l in layers[1:]))
    has_sort = float("sort" in enc.get("x", {}))
    has_color = float("color" in enc)
    return onehot + [n_colors / 12.0, has_title, has_axis, has_annot, len(layers) / 3.0, has_sort, has_color]


def behavior_features(b: dict):
    """dict perilaku -> vektor fitur (dim 6).
    Kunci: hints, revisions, time_on_task, clicks, chart_type_changes, idle_ratio (0..1)."""
    return [
        math.log1p(b["hints"]) / 3, math.log1p(b["revisions"]) / 3,
        math.log1p(b["time_on_task"]) / 6, math.log1p(b["clicks"]) / 4,
        math.log1p(b["chart_type_changes"]) / 3,
        float(b.get("idle_ratio", 0.0)),
    ]


# ----------------------------- generator -----------------------------
def make_vega_spec(level, rg, nrng):
    mark = rg.choice(MARKS)
    n_colors = int(np.clip(nrng.poisson(MEAN_COLORS[level]), 1, 12))
    enc = {"x": {"field": "kategori", "type": "nominal"},
           "y": {"field": "nilai", "type": "quantitative"}}
    if rg.random() < P_AXIS[level]:
        enc["x"]["title"], enc["y"]["title"] = "Kategori", "Nilai"
    if n_colors > 1:
        enc["color"] = {"field": "seri", "type": "nominal"}
    if rg.random() < 0.3 + 0.1 * level:
        enc["x"]["sort"] = "-y"
    layers = [{"mark": mark, "encoding": enc}]
    if rg.random() < P_ANNOT[level]:
        layers.append({"mark": "text", "encoding": {"text": {"field": "label"}}})
    if rg.random() < P_RULE[level]:
        layers.append({"mark": "rule", "encoding": {"y": {"datum": 0}}})
    spec = {"usermeta": {"n_color_categories": n_colors}}
    if rg.random() < P_TITLE[level]:
        spec["title"] = "Judul grafik"
    if len(layers) > 1:
        spec["layer"] = layers
    else:
        spec.update(layers[0])
    return spec


def make_behavior(level, nrng):
    return {
        "hints": int(nrng.poisson(HINTS[level])),
        "revisions": int(nrng.poisson(REVS[level])),
        "time_on_task": float(np.exp(nrng.normal(LOG_TIME[level], 0.4))),
        "clicks": int(nrng.poisson(CLICKS[level])),
        "chart_type_changes": int(nrng.poisson(TYPE_CHG[level])),
    }


def _text_level(l, rg, p_corrupt=P_CORRUPT):
    r = rg.random()
    if r < p_corrupt:
        return rg.randrange(6)
    if r < p_corrupt + P_TEXT_NOISE:
        return _clip(l + rg.choice([-1, 1]))
    return l


def _other_level(l, rg, p_corrupt=P_CORRUPT):
    return rg.randrange(6) if rg.random() < p_corrupt else l


def make_session(rg, nrng, cg, scenario="base"):
    """rg/nrng: aliran acak lama (urutan draw TIDAK diubah, agar data 'base' = data M3).
    cg: aliran acak terpisah untuk keadaan laten dan idle_ratio."""
    difficulty, topic, task = rg.randrange(N_DIFFICULTIES), rg.randrange(N_TOPICS), rg.randrange(N_TASKS)
    mu = [1.2, 2.5, 3.8][difficulty]
    l = _clip(int(round(nrng.normal(mu, 1.3))))

    disengaged = cg.random() < P_DISENGAGED
    if scenario == "cue":
        pc = CORRUPT_CUE[disengaged]
        p_text, p_chart, p_beh = pc["text"], pc["chart"], pc["behavior"]
    else:
        p_text = p_chart = p_beh = P_CORRUPT

    elapsed, steps = 0.0, []
    for t in range(N_STEPS):
        dt = 0.0
        if t > 0:
            dt = float(np.clip(np.exp(nrng.normal(math.log(80), 0.8)), 10, 600))
            if dt > 180:   # jeda panjang -> level meloncat
                l = _clip(l + rg.choice([-2, -1, 0, 1, 2]))
            else:          # jeda pendek -> level cenderung bertahan
                l = _clip(l + rg.choices([-1, 0, 1], [0.2, 0.6, 0.2])[0])
        elapsed += dt
        tl = _text_level(l, rg, p_text)
        tpl = rg.randrange(N_TEMPLATES)
        text = _build_text(rg, BLOOM[tl], tpl)
        spec = make_vega_spec(_other_level(l, rg, p_chart), rg, nrng)
        behavior = make_behavior(_other_level(l, rg, p_beh), nrng)
        behavior["idle_ratio"] = min(1.0, max(0.0, cg.gauss(IDLE_MEAN[disengaged], IDLE_STD)))
        steps.append({"text": text, "spec": spec, "behavior": behavior,
                      "dt": dt, "elapsed": elapsed, "text_level": tl})
    return {"steps": steps, "topic": topic, "difficulty": difficulty, "task": task,
            "label": l, "disengaged": disengaged}


def generate_sessions(n_sessions: int, seed: int = 42, scenario: str = "base"):
    assert scenario in ("base", "cue")
    rg, nrng, cg = random.Random(seed), np.random.default_rng(seed), random.Random(seed + 7919)
    return [make_session(rg, nrng, cg, scenario) for _ in range(n_sessions)]


def split_sessions(sessions, seed: int = 42):
    idx = list(range(len(sessions)))
    random.Random(seed + 1).shuffle(idx)
    n_tr, n_va = int(0.70 * len(idx)), int(0.15 * len(idx))
    pick = lambda ids: [sessions[i] for i in ids]
    return pick(idx[:n_tr]), pick(idx[n_tr:n_tr + n_va]), pick(idx[n_tr + n_va:])


def all_texts(sessions):
    return [st["text"] for s in sessions for st in s["steps"]]


# ----------------------------- Dataset -----------------------------
class MultimodalSessionDataset(Dataset):
    def __init__(self, sessions, vocab, max_tokens: int = 48):
        n, T = len(sessions), N_STEPS
        self.input_ids = torch.full((n, T, max_tokens), vocab.pad_id, dtype=torch.long)
        self.tok_mask = torch.zeros((n, T, max_tokens), dtype=torch.bool)
        self.chart = torch.zeros(n, T, CHART_DIM)
        self.behavior = torch.zeros(n, T, BEHAV_DIM)
        self.time_feat = torch.zeros(n, T, TIME_DIM)
        self.tau = torch.zeros(n, T)  # waktu kumulatif (menit)
        self.topic = torch.tensor([s["topic"] for s in sessions])
        self.difficulty = torch.tensor([s["difficulty"] for s in sessions])
        self.task = torch.tensor([s["task"] for s in sessions])
        self.label = torch.tensor([s["label"] for s in sessions])
        self.disengaged = torch.tensor([int(s["disengaged"]) for s in sessions])  # hanya diagnostik
        for i, s in enumerate(sessions):
            for t, st in enumerate(s["steps"]):
                ids = vocab.encode(st["text"], max_tokens)
                self.input_ids[i, t, :len(ids)] = torch.tensor(ids)
                self.tok_mask[i, t, :len(ids)] = True
                self.chart[i, t] = torch.tensor(chart_features(st["spec"]))
                self.behavior[i, t] = torch.tensor(behavior_features(st["behavior"]))
                self.time_feat[i, t] = torch.tensor([
                    math.log1p(st["dt"]) / 6, t / (T - 1), math.log1p(st["elapsed"]) / 8])
                self.tau[i, t] = st["elapsed"] / 60.0

    def __len__(self):
        return len(self.label)

    def __getitem__(self, i):
        return {
            "input_ids": self.input_ids[i], "tok_mask": self.tok_mask[i],
            "chart": self.chart[i], "behavior": self.behavior[i],
            "time_feat": self.time_feat[i], "tau": self.tau[i],
            "topic": self.topic[i], "difficulty": self.difficulty[i],
            "task": self.task[i], "label": self.label[i],
            "disengaged": self.disengaged[i],
        }


if __name__ == "__main__":
    from collections import Counter
    for scen in ("base", "cue"):
        ss = generate_sessions(2000, seed=1, scenario=scen)
        print(f"\n=== skenario: {scen} ===")
        print("distribusi label akhir:", {BLOOM[k]: v for k, v in sorted(Counter(s['label'] for s in ss).items())})
        for flag, name in ((False, "terlibat"), (True, "tidak terlibat")):
            grp = [s for s in ss if s["disengaged"] == flag]
            ok = np.mean([s["steps"][-1]["text_level"] == s["label"] for s in grp])
            idle = np.mean([np.mean([st["behavior"]["idle_ratio"] for st in s["steps"]]) for s in grp])
            print(f"  {name:15s} n={len(grp):4d} | teks akhir = label: {ok:.2f} | rata-rata idle_ratio: {idle:.2f}")
    print("\nchart_features dim:", len(chart_features(ss[0]['steps'][-1]['spec'])),
          "| behavior dim:", len(behavior_features(ss[0]['steps'][-1]['behavior'])))