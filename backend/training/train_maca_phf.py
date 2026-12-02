import argparse
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from backend.data.synthetic_bloom import BLOOM
from backend.data.synthetic_multimodal import (MultimodalSessionDataset, all_texts,
                                               generate_sessions, split_sessions)
from backend.data.tokenizer import Vocab
from backend.evaluation.metrics import classification_report_dict, count_parameters
from backend.models.maca_phf.model import MACAModel
from backend.models.maca_phf.model_gated import MACAGatedModel

ALL = "text,chart,behavior,time,context"
# nama: (modalities, fusion, catt, gate)
PRESETS = {
    "m3-0": ("text", "static", "none", "none"),
    "m3-1": ("text,chart", "static", "none", "none"),
    "m3-2": ("text,chart,behavior", "static", "none", "none"),
    "m3-3": (ALL, "static", "none", "none"),
    "m3-4": (ALL, "mcf", "none", "none"),
    "m3-5": (ALL, "mcf", "time", "none"),
    "m3-6": (ALL, "mcf", "cog", "none"),
    "m3-7": (ALL, "mcf", "both", "none"),
    "m4-1": (ALL, "mcf", "none", "uniform"),   # recurrent state, bobot seragam (kontrol)
    "m4-2": (ALL, "mcf", "none", "input"),     # gating dari h_t saja
    "m4-3": (ALL, "mcf", "none", "state"),     # gating dari [h_t || z_{t-1}]
    "m4-4": (ALL, "mcf", "none", "oracle"),    # DIAGNOSTIK batas atas, bukan model
}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_dev(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    loss_sum, probs, labels, gammas, dis, aff = 0.0, [], [], [], [], []
    for batch in loader:
        batch = to_dev(batch, device)
        logits, aux = model(batch)
        loss_sum += criterion(logits, batch["label"]).item() * len(batch["label"])
        probs.append(torch.softmax(logits, -1).cpu())
        labels.append(batch["label"].cpu())
        gammas.append(aux["gamma"][:, -1].cpu())   # bobot modality pada interaksi terakhir
        dis.append(batch["disengaged"].cpu())
        if "affect_logits" in aux:
            aff.append(aux["affect_logits"].argmax(-1).cpu())
    probs, labels = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    gam, dis = torch.cat(gammas), torch.cat(dis).bool()
    by_group = {}
    for name, mask in (("engaged", ~dis), ("disengaged", dis)):
        by_group[name] = gam[mask].mean(0).numpy() if mask.any() else None
    extra = {}
    if aff:
        yd = dis.numpy().astype(int)
        ap_ = torch.cat(aff).numpy()
        extra = {"affect_acc": accuracy_score(yd, ap_),
                 "affect_f1": f1_score(yd, ap_, average="macro", zero_division=0),
                 "affect_majority": max(yd.mean(), 1 - yd.mean())}
    return loss_sum / len(labels), probs.argmax(1), probs, labels, gam.mean(0).numpy(), by_group, extra


@torch.no_grad()
def latency_ms(model, loader, device, n_runs=30):
    model.eval()
    one = {k: v[:1].to(device) for k, v in next(iter(loader)).items()}
    for _ in range(3):
        model(one)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model(one)
    return (time.perf_counter() - t0) / n_runs * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default=None)
    ap.add_argument("--modalities", default=ALL)
    ap.add_argument("--fusion", choices=["static", "mcf"], default="mcf")
    ap.add_argument("--catt", choices=["none", "time", "cog", "both"], default="none")
    ap.add_argument("--gate", choices=["none", "uniform", "input", "state", "oracle"], default="none")
    ap.add_argument("--scenario", choices=["base", "cue"], default="base")
    ap.add_argument("--d_state", type=int, default=32)
    ap.add_argument("--aux_affect", type=float, default=0.0,
                    help="bobot loss head afektif (supervisi keterlibatan pada z); 0 = mati")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n_sessions", type=int, default=3000)
    ap.add_argument("--max_tokens", type=int, default=48)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--csv", default="results/m4b_results.csv")
    ap.add_argument("--save", default=None, help="path checkpoint .pt untuk API (hanya model gated)")
    args = ap.parse_args()

    if args.preset:
        mods, args.fusion, args.catt, args.gate = PRESETS[args.preset]
    else:
        mods = args.modalities
    mods = mods.split(",")
    if args.aux_affect > 0 and args.gate == "none":
        ap.error("--aux_affect hanya untuk model gated (preset m4-*)")
    if args.save and args.gate == "none":
        ap.error("--save hanya untuk model gated (preset m4-*)")
    name = args.preset or f"{'+'.join(mods)}|{args.fusion}|{args.catt}|{args.gate}"

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device} | run = {name} | scenario = {args.scenario} | "
          f"aux_affect = {args.aux_affect} | seed = {args.seed}")

    sessions = generate_sessions(args.n_sessions, args.seed, args.scenario)
    tr, va, te = split_sessions(sessions, args.seed)
    vocab = Vocab(max_size=10000).build(all_texts(tr))  # vocab dari train saja
    mk = lambda s, sh: DataLoader(MultimodalSessionDataset(s, vocab, args.max_tokens),
                                  batch_size=args.batch_size, shuffle=sh)
    tr_dl, va_dl, te_dl = mk(tr, True), mk(va, False), mk(te, False)

    if args.gate == "none":
        model = MACAModel(len(vocab), vocab.pad_id, modalities=mods, fusion=args.fusion,
                          catt=args.catt, max_tokens=args.max_tokens, n_classes=len(BLOOM))
    else:
        model = MACAGatedModel(len(vocab), vocab.pad_id, modalities=mods, gate=args.gate,
                               d_state=args.d_state, max_tokens=args.max_tokens,
                               n_classes=len(BLOOM))
    model.to(device)
    print(f"modalities={model.modalities} fusion={args.fusion} catt={args.catt} gate={args.gate} "
          f"| params={count_parameters(model):,} | train/val/test={len(tr)}/{len(va)}/{len(te)}")

    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    best_f1, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        for batch in tr_dl:
            batch = to_dev(batch, device)
            opt.zero_grad()
            logits, aux = model(batch)
            loss = criterion(logits, batch["label"])
            if args.aux_affect > 0:
                loss = loss + args.aux_affect * criterion(aux["affect_logits"], batch["disengaged"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item() * len(batch["label"])
        va_loss, p, pr, lab, _, _, _ = evaluate(model, va_dl, device, criterion)
        rep = classification_report_dict(lab, p, pr)
        print(f"ep {ep:02d} | train_loss {run/len(tr_dl.dataset):.4f} | val_loss {va_loss:.4f} | "
              f"val_acc {rep['accuracy']:.3f} | val_f1 {rep['macro_f1']:.3f}")
        if rep["macro_f1"] > best_f1:   # seleksi model hanya dari F1 Bloom
            best_f1 = rep["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        torch.save({
            "state_dict": best_state,
            "config": {"modalities": list(model.modalities), "gate": args.gate,
                       "d_state": args.d_state, "max_tokens": args.max_tokens,
                       "n_classes": len(BLOOM), "aux_affect": args.aux_affect,
                       "scenario": args.scenario, "seed": args.seed},
            "vocab_itos": list(vocab.itos),
        }, args.save)
        print("checkpoint disimpan:", args.save)
    _, p, pr, lab, gamma, grp, extra = evaluate(model, te_dl, device, criterion)
    rep = classification_report_dict(lab, p, pr)
    rep["params"] = count_parameters(model)
    rep["latency_ms"] = latency_ms(model, te_dl, device)

    print("\n=== TEST ===")
    for k, v in rep.items():
        print(f"{k:16s}: {v:.4f}" if isinstance(v, float) else f"{k:16s}: {v:,}")
    if args.aux_affect > 0 and extra:
        print(f"head afektif (terlibat vs tidak): acc {extra['affect_acc']:.3f} | "
              f"F1 {extra['affect_f1']:.3f} | baseline mayoritas {extra['affect_majority']:.3f}")

    fmt = lambda arr: {m: round(float(g), 3) for m, g in zip(model.modalities, arr)}
    print("bobot modality (interaksi terakhir, rata-rata):", fmt(gamma))
    gaps = {}
    if grp["engaged"] is not None and grp["disengaged"] is not None:
        print("  sesi terlibat      :", fmt(grp["engaged"]))
        print("  sesi tidak terlibat:", fmt(grp["disengaged"]))
        for m in ("text", "chart"):
            if m in model.modalities:
                i = model.modalities.index(m)
                gaps[m] = float(grp["engaged"][i] - grp["disengaged"][i])
        print("  selisih (terlibat - tidak terlibat):", {k: round(v, 3) for k, v in gaps.items()})
    if args.gate == "none" and args.catt in ("time", "both"):
        lam = torch.nn.functional.softplus(model.seq.raw_lambda).detach().cpu().numpy().round(3)
        print("lambda B_time per head:", lam)

    nan = float("nan")
    use_aff = args.aux_affect > 0 and bool(extra)
    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    new = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["preset", "scenario", "seed", "aux_affect", "accuracy", "macro_f1", "ece",
                        "params", "latency_ms", "text_gap", "chart_gap", "affect_acc", "affect_f1"])
        w.writerow([name, args.scenario, args.seed, args.aux_affect,
                    f"{rep['accuracy']:.4f}", f"{rep['macro_f1']:.4f}", f"{rep['ece']:.4f}",
                    rep["params"], f"{rep['latency_ms']:.3f}",
                    f"{gaps.get('text', nan):.4f}", f"{gaps.get('chart', nan):.4f}",
                    f"{extra['affect_acc']:.4f}" if use_aff else nan,
                    f"{extra['affect_f1']:.4f}" if use_aff else nan])


if __name__ == "__main__":
    main()