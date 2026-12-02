import time
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10):
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def classification_report_dict(labels, preds, probs):
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_precision": p,
        "macro_recall": r,
        "macro_f1": f1,
        "ece": expected_calibration_error(probs, labels),
    }


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def measure_latency_ms(model, sample_batch, device, n_runs: int = 50):
    model.eval()
    ids, mask = sample_batch[0][:1].to(device), sample_batch[1][:1].to(device)
    for _ in range(5):  # warm-up
        model(ids, mask)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model(ids, mask)
    return (time.perf_counter() - t0) / n_runs * 1000