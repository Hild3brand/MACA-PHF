import argparse

import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from backend.data.synthetic_bloom import BLOOM, split_dataset
from backend.evaluation.metrics import (classification_report_dict, count_parameters, measure_latency_ms)
from backend.models.pretrained.roberta_model import XLMRClassifier
from backend.training.train_basic import evaluate, set_seed

MODEL_NAME = "FacebookAI/xlm-roberta-base"


def make_loader(texts, labels, tokenizer, batch_size, max_length, shuffle):
    items = list(zip(texts, labels))

    def collate(batch):
        txts, ys = zip(*batch)
        enc = tokenizer(list(txts), padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"].bool(), torch.tensor(ys)

    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["frozen", "finetune"], default="frozen")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=8)     # cpu.yaml: 4-8
    ap.add_argument("--max_length", type=int, default=64)    # cpu.yaml: 64
    ap.add_argument("--lr", type=float, default=None,
                    help="default: 1e-3 (frozen) / 2e-5 encoder (finetune)")
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--n_per_class", type=int, default=100)  # kecil dulu untuk CPU
    ap.add_argument("--freeze_embeddings", action="store_true",
                    help="saran untuk CPU saat --mode finetune")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split_mode", choices=["random", "template"], default="template")
    ap.add_argument("--noise", type=float, default=0.10)
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")

    tr_x, tr_y, va_x, va_y, te_x, te_y = split_dataset(
    args.n_per_class, args.seed, mode=args.split_mode, train_noise=args.noise)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tr_dl = make_loader(tr_x, tr_y, tokenizer, args.batch_size, args.max_length, True)
    va_dl = make_loader(va_x, va_y, tokenizer, args.batch_size, args.max_length, False)
    te_dl = make_loader(te_x, te_y, tokenizer, args.batch_size, args.max_length, False)

    model = XLMRClassifier(
        MODEL_NAME, n_classes=len(BLOOM),
        freeze_encoder=(args.mode == "frozen"),
        freeze_embeddings=args.freeze_embeddings,
    ).to(device)

    total = sum(p.numel() for p in model.parameters())
    print(f"xlmr-{args.mode}: trainable {count_parameters(model):,} / total {total:,}")

    enc_lr = args.lr if args.lr is not None else (2e-5 if args.mode == "finetune" else 1e-3)
    groups = [{"params": model.classifier.parameters(), "lr": args.head_lr}]
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    if enc_params:
        groups.append({"params": enc_params, "lr": enc_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)

    steps = len(tr_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    criterion = nn.CrossEntropyLoss()

    mlf = None
    if args.mlflow:
        try:
            import mlflow as mlf
            mlf.set_experiment("maca-phf-student-a")
            mlf.start_run(run_name=f"m2-xlmr-{args.mode}")
            mlf.log_params(vars(args))
        except ImportError:
            print("[peringatan] mlflow belum terpasang, lanjut tanpa tracking.")
            mlf = None

    best_f1, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        run_loss = 0.0
        for step, (ids, mask, y) in enumerate(tr_dl, 1):
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(ids, mask), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            run_loss += loss.item() * y.size(0)
            if step % 10 == 0:
                print(f"  ep {ep} step {step}/{len(tr_dl)} loss {loss.item():.4f}")
        va_loss, va_pred, va_prob, va_lab = evaluate(model, va_dl, device, criterion)
        rep = classification_report_dict(va_lab, va_pred, va_prob)
        tr_loss = run_loss / len(tr_dl.dataset)
        print(f"ep {ep:02d} | train_loss {tr_loss:.4f} | val_loss {va_loss:.4f} | "
              f"val_acc {rep['accuracy']:.3f} | val_f1 {rep['macro_f1']:.3f}")
        if mlf:
            mlf.log_metrics({"train_loss": tr_loss, "val_loss": va_loss,
                             "val_f1": rep["macro_f1"]}, step=ep)
        if rep["macro_f1"] > best_f1:
            best_f1 = rep["macro_f1"]
            # simpan hanya parameter yang dilatih (hemat RAM; bukan seluruh 1 GB)
            best_state = {n: p.detach().cpu().clone()
                          for n, p in model.named_parameters() if p.requires_grad}

    model.load_state_dict(best_state, strict=False)
    _, te_pred, te_prob, te_lab = evaluate(model, te_dl, device, criterion)
    rep = classification_report_dict(te_lab, te_pred, te_prob)
    rep["trainable_params"] = count_parameters(model)
    rep["total_params"] = total
    rep["latency_ms"] = measure_latency_ms(model, next(iter(te_dl)), device, n_runs=20)
    print("\n=== TEST ===")
    for k, v in rep.items():
        print(f"{k:16s}: {v:.4f}" if isinstance(v, float) else f"{k:16s}: {v:,}")
    if mlf:
        mlf.log_metrics({f"test_{k}": float(v) for k, v in rep.items()}); mlf.end_run()


if __name__ == "__main__":
    main()