import argparse

import numpy as np
import pandas as pd
from scipy import stats

NAMES = {
            "m3-3": "A3 multimodal statis", "m3-7": "A4 + CATT",
            "m4-3": "A5 + gating (lam=0)", "m4-3+aux1": "A5 + gating + aux afektif (lam=1)",
            "a0": "A0 MLP (teks terakhir)",
            "a1": "A1 Transformer scratch (teks terakhir)",
            "a2": "A2 XLM-R fine-tuned (teks terakhir)",
        }


def load(csv, scenario):
    d = pd.read_csv(csv)
    d = d[d.scenario == scenario].copy()
    d["config"] = [p if a <= 0 else f"{p}+aux{a:g}" for p, a in zip(d.preset, d.aux_affect)]
    # bila ada run ganda (config, seed), pakai yang terakhir
    return d.drop_duplicates(["config", "seed"], keep="last")


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m, run, adj = len(p), 0.0, np.empty(len(p))
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/m4b_results.csv")
    ap.add_argument("--scenario", default="base")
    ap.add_argument("--configs", default="m3-3,m3-7,m4-3,m4-3+aux1")
    ap.add_argument("--pairs", default="m3-3:m3-7,m3-7:m4-3,m3-7:m4-3+aux1,m3-3:m4-3",
                    help="a:b berarti selisih = b - a")
    ap.add_argument("--metric", default="macro_f1")
    args = ap.parse_args()

    d = load(args.csv, args.scenario)
    configs = args.configs.split(",")
    wide = d[d.config.isin(configs)].pivot(index="seed", columns="config", values=args.metric)
    missing = [c for c in configs if c not in wide.columns]
    if missing:
        raise SystemExit(f"config tidak ada di CSV: {missing}")
    wide = wide[configs].dropna()
    n = len(wide)
    print(f"skenario={args.scenario} | metrik={args.metric} | n seed lengkap={n} "
          f"(seed: {list(wide.index)})")
    if n < 6:
        print("PERINGATAN: n < 6 -> Wilcoxon dua sisi tidak bisa menghasilkan p < 0,05.")

    print("\n=== Rata-rata +- SD ===")
    for m in ("accuracy", "macro_f1", "ece"):
        w = d[d.config.isin(configs)].pivot(index="seed", columns="config", values=m)[configs].loc[wide.index]
        print(f"[{m}]")
        for c in configs:
            print(f"  {NAMES.get(c, c):42s} {w[c].mean():.3f} +- {w[c].std(ddof=1):.3f}")

    print(f"\n=== Selisih berpasangan ({args.metric}, b - a) ===")
    rows = []
    for pair in args.pairs.split(","):
        a, b = pair.split(":")
        diff = (wide[b] - wide[a]).to_numpy()
        mean, sd = diff.mean(), diff.std(ddof=1)
        lo, hi = stats.t.interval(0.95, n - 1, loc=mean, scale=sd / np.sqrt(n)) if sd > 0 else (mean, mean)
        try:
            p_w = stats.wilcoxon(diff).pvalue
        except ValueError:      # semua selisih nol
            p_w = 1.0
        p_t = stats.ttest_1samp(diff, 0.0).pvalue if sd > 0 else 1.0
        rows.append((a, b, mean, lo, hi, int((diff > 0).sum()), p_w, p_t, mean / sd if sd > 0 else np.nan))
    adj_w = holm([r[6] for r in rows])
    for r, aw in zip(rows, adj_w):
        a, b, mean, lo, hi, wins, p_w, p_t, dz = r
        print(f"{a} -> {b}: selisih {mean:+.3f} (CI95 {lo:+.3f}..{hi:+.3f}) | seed lebih baik {wins}/{n} | "
              f"Wilcoxon p={p_w:.3f} (Holm {aw:.3f}) | t p={p_t:.3f} | dz={dz:.2f}")

    if len(configs) >= 3:
        stat, p = stats.friedmanchisquare(*[wide[c] for c in configs])
        print(f"\nFriedman ({len(configs)} konfigurasi, n={n}): chi2={stat:.2f}, p={p:.4f}")


if __name__ == "__main__":
    main()