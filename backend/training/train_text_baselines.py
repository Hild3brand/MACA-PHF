import argparse
import csv
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from backend.data.dataset import TextClsDataset, make_collate
from backend.data.synthetic_bloom import BLOOM
from backend.data.synthetic_multimodal import generate_sessions, split_sessions
from backend.data.tokenizer import Vocab
from backend.evaluation.metrics import (classification_report_dict, count_parameters,
                                        measure_latency_ms)
from backend.models.baselines.mlp import BoWMLP
from backend.models.basic_transformer.classifier import BasicTransformerClassifier
from backend.training.train_basic import evaluate, set_seed

DEFAULTS = {  # epochs, batch_size, lr
    "a0": (30, 16, 3e-3),   # MLP bag-of-words
    "a1": (30, 16, 3e-3),   # Basic Transformer scratch
    "a2": (3, 8, None),     # XLM-R fine-tuned (embedding dibekukan)
}


def fit(model, tr_dl, va_dl, device, epochs, opt, sched=None):
    criterion = nn.CrossEntropyLoss()
    best_f1, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        run = 0.0
        for ids, mask, y in tr_dl:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(ids, mask), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            run += loss.item() * y.size(0)
        va_loss, pred, prob, lab = evaluate(model, va_dl, device, criterion)
        rep = classification_report_dict(lab, pred, prob)
        print(f"ep {ep:02d} | train_loss {run/len(tr_dl.dataset):.4f} | val_loss {va_loss:.4f} | "
              f"val_acc {rep['accuracy']:.3f} | val_f1 {rep['macro_f1']:.3f}")
        if rep["macro_f1"] > best_f1:
            best_f1 = rep["macro_f1"]
            best_state = {n: prm.detach().cpu().clone()
                          for n, prm in model.named_parameters() if prm.requires_grad}
    model.load_state_dict(best_state, strict=False)
    return criterion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["a0", "a1", "a2"], required=True)
    ap.add_argument("--scenario", choices=["base", "cue"], default="base")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_sessions", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max_length", type=int, default=64)
    ap.add_argument("--csv", default="results/m4b_results.csv")
    args = ap.parse_args()

    epochs, bs, lr = DEFAULTS[args.model]
    epochs = args.epochs or epochs
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device} | model = {args.model} | scenario = {args.scenario} | seed = {args.seed}")

    sessions = generate_sessions(args.n_sessions, args.seed, args.scenario)
    tr, va, te = split_sessions(sessions, args.seed)       # split identik dengan A3-A5
    txt = lambda ss: [s["steps"][-1]["text"] for s in ss]  # hanya teks interaksi terakhir
    lab = lambda ss: [s["label"] for s in ss]

    if args.model in ("a0", "a1"):
        vocab = Vocab(max_size=10000).build(txt(tr))
        collate = make_collate(vocab.pad_id)
        mk = lambda ss, sh: DataLoader(TextClsDataset(txt(ss), lab(ss), vocab, args.max_length),
                                       batch_size=bs, shuffle=sh, collate_fn=collate)
        tr_dl, va_dl, te_dl = mk(tr, True), mk(va, False), mk(te, False)
        if args.model == "a0":
            model = BoWMLP(len(vocab), n_classes=len(BLOOM), pad_id=vocab.pad_id)
        else:
            model = BasicTransformerClassifier(
                len(vocab), n_classes=len(BLOOM), pad_id=vocab.pad_id,
                d_model=32, n_heads=4, n_layers=2, d_ff=128,
                max_len=args.max_length, dropout=0.1)
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        sched = None
    else:
        from transformers import AutoTokenizer, get_linear_schedule_with_warmup
        from backend.models.pretrained.roberta_model import XLMRClassifier
        from backend.training.train_roberta import MODEL_NAME, make_loader
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        tr_dl = make_loader(txt(tr), lab(tr), tok, bs, args.max_length, True)
        va_dl = make_loader(txt(va), lab(va), tok, bs, args.max_length, False)
        te_dl = make_loader(txt(te), lab(te), tok, bs, args.max_length, False)
        model = XLMRClassifier(MODEL_NAME, n_classes=len(BLOOM), freeze_encoder=False,
                               freeze_embeddings=True).to(device)
        enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(
            [{"params": model.classifier.parameters(), "lr": 1e-3},
             {"params": enc_params, "lr": 2e-5}], weight_decay=0.01)
        steps = len(tr_dl) * epochs
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    print(f"params trainable={count_parameters(model):,} | train/val/test={len(tr)}/{len(va)}/{len(te)}")
    criterion = fit(model, tr_dl, va_dl, device, epochs, opt, sched)

    _, pred, prob, labels = evaluate(model, te_dl, device, criterion)
    rep = classification_report_dict(labels, pred, prob)
    rep["params"] = count_parameters(model)
    rep["latency_ms"] = measure_latency_ms(model, next(iter(te_dl)), device, n_runs=20)
    print("\n=== TEST ===")
    for k, v in rep.items():
        print(f"{k:16s}: {v:.4f}" if isinstance(v, float) else f"{k:16s}: {v:,}")

    nan = float("nan")
    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    new = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["preset", "scenario", "seed", "aux_affect", "accuracy", "macro_f1", "ece",
                        "params", "latency_ms", "text_gap", "chart_gap", "affect_acc", "affect_f1"])
        w.writerow([args.model, args.scenario, args.seed, 0.0, f"{rep['accuracy']:.4f}",
                    f"{rep['macro_f1']:.4f}", f"{rep['ece']:.4f}", rep["params"],
                    f"{rep['latency_ms']:.3f}", nan, nan, nan, nan])


if __name__ == "__main__":
    main()