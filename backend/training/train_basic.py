import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from backend.data.dataset import TextClsDataset, make_collate
from backend.data.synthetic_bloom import BLOOM, split_dataset
from backend.data.tokenizer import Vocab
from backend.evaluation.metrics import (classification_report_dict, count_parameters, measure_latency_ms)
from backend.models.baselines.mlp import BoWMLP
from backend.models.basic_transformer.classifier import BasicTransformerClassifier


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss, all_probs, all_labels = 0.0, [], []
    for ids, mask, y in loader:
        ids, mask, y = ids.to(device), mask.to(device), y.to(device)
        logits = model(ids, mask)
        total_loss += criterion(logits, y).item() * y.size(0)
        all_probs.append(torch.softmax(logits, -1).cpu())
        all_labels.append(y.cpu())
    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()
    return total_loss / len(labels), probs.argmax(1), probs, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "transformer"], default="transformer")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=16)   # cpu.yaml: 4-16
    ap.add_argument("--max_length", type=int, default=64)   # cpu.yaml: 64, colab: 128
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--n_per_class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split_mode", choices=["random", "template"], default="template")
    ap.add_argument("--noise", type=float, default=0.10)
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")

    tr_x, tr_y, va_x, va_y, te_x, te_y = split_dataset(args.n_per_class, args.seed, mode=args.split_mode, train_noise=args.noise)

    vocab = Vocab(max_size=10000).build(tr_x)  # vocab dari train saja
    collate = make_collate(vocab.pad_id)
    mk = lambda x, y, sh: DataLoader(TextClsDataset(x, y, vocab, args.max_length),
                                     batch_size=args.batch_size, shuffle=sh, collate_fn=collate)
    tr_dl, va_dl, te_dl = mk(tr_x, tr_y, True), mk(va_x, va_y, False), mk(te_x, te_y, False)

    if args.model == "mlp":
        model = BoWMLP(len(vocab), n_classes=len(BLOOM), pad_id=vocab.pad_id)
    else:
        model = BasicTransformerClassifier(
            len(vocab), n_classes=len(BLOOM), pad_id=vocab.pad_id,
            d_model=32, n_heads=4, n_layers=2, d_ff=128,
            max_len=args.max_length, dropout=0.1)
    model.to(device)
    print(f"{args.model}: {count_parameters(model):,} trainable params, vocab={len(vocab)}")

    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    mlf = None
    if args.mlflow:
        try:
            import mlflow as mlf
            mlf.set_experiment("maca-phf-student-a")
            mlf.start_run(run_name=f"m1-{args.model}")
            mlf.log_params(vars(args))
        except ImportError:
            print("[peringatan] mlflow belum terpasang, lanjut tanpa tracking "
                  "(pip install mlflow bila ingin dipakai).")
            mlf = None
            
    best_f1, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        run_loss = 0.0
        for ids, mask, y in tr_dl:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(ids, mask), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run_loss += loss.item() * y.size(0)
        va_loss, va_pred, va_prob, va_lab = evaluate(model, va_dl, device, criterion)
        rep = classification_report_dict(va_lab, va_pred, va_prob)
        print(f"ep {ep:02d} | train_loss {run_loss/len(tr_dl.dataset):.4f} | "
              f"val_loss {va_loss:.4f} | val_acc {rep['accuracy']:.3f} | val_f1 {rep['macro_f1']:.3f}")
        if mlf: mlf.log_metrics({"train_loss": run_loss/len(tr_dl.dataset),
                                 "val_loss": va_loss, "val_f1": rep["macro_f1"]}, step=ep)
        if rep["macro_f1"] > best_f1:
            best_f1 = rep["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    _, te_pred, te_prob, te_lab = evaluate(model, te_dl, device, criterion)
    rep = classification_report_dict(te_lab, te_pred, te_prob)
    rep["params"] = count_parameters(model)
    rep["latency_ms"] = measure_latency_ms(model, next(iter(te_dl)), device)
    print("\n=== TEST ===")
    for k, v in rep.items():
        print(f"{k:16s}: {v:.4f}" if isinstance(v, float) else f"{k:16s}: {v}")
    if mlf:
        mlf.log_metrics({f"test_{k}": float(v) for k, v in rep.items()}); mlf.end_run()


if __name__ == "__main__":
    main()