"""Summarise screen.py runs: per-condition means, paired bootstrap CI vs a reference,
latency, and a GT-oracle for per-image resolution choice under a compute budget.

Usage: python -m methods.inference.tables.analyze RUN_DIR [RUN_DIR ...] [--ref mean] [--budget 1.05]
GT is used only in the oracle (an upper bound), never as a method.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ["absrel", "delta1", "rmse"]



def load(runs):
    table = defaultdict(dict)  # (quant, condition) -> index -> row
    for run in runs:
        for r in csv.DictReader(open(Path(run) / "metrics.csv")):
            key = r["condition"] if r["quant"] == "4bit" else f'{r["condition"]}@{r["quant"]}'
            table[key][int(r["index"])] = {
                k: (float(r[k]) if r[k] not in ("", "None") else None)
                for k in METRICS + ["t_total"]
            }
    return table


def paired_ci(a, b, n_boot=10000, seed=0):
    """Relative change of the mean (b vs a), with a paired bootstrap 95% CI, in %."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boot = (b[idx].mean(1) / a[idx].mean(1) - 1) * 100
    return (b.mean() / a.mean() - 1) * 100, np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def summary(table, ref):
    images = sorted(table[ref])
    ref_t = np.mean([table[ref][i]["t_total"] for i in images])
    print(f"n={len(images)} images; reference = {ref}; change = (cond/ref - 1) in %, 95% paired bootstrap CI")
    print(f'{"condition":24s} {"AbsRel":>9s} {"dAbsRel% [CI]":>24s} {"delta1":>8s} {"RMSE":>8s} {"dRMSE%":>7s} {"time x":>7s}')
    for cond in sorted(table, key=lambda c: np.mean([table[c][i]["absrel"] for i in images])):
        if set(table[cond]) != set(images):
            print(f"{cond:24s} skipped: image set differs")
            continue
        get = lambda m, c=cond: [table[c][i][m] for i in images]
        d, lo, hi = paired_ci(get("absrel", ref), get("absrel"))
        dr = (np.mean(get("rmse")) / np.mean(get("rmse", ref)) - 1) * 100
        t = get("t_total")
        tx = f"{np.mean(t) / ref_t:.2f}" if None not in t else "  -"
        print(f"{cond:24s} {np.mean(get('absrel')):9.5f} {d:+7.2f} [{lo:+6.2f},{hi:+6.2f}] "
              f"{np.mean(get('delta1')):8.5f} {np.mean(get('rmse')):8.4f} {dr:+7.2f} {tx:>7s}")


def resolution_oracle(table, budget):
    images = sorted(table["mean"])
    names = sorted([n for n in table if n[3:].isdigit() and n.startswith("res")] + ["mean"],
                   key=lambda n: 640 if n == "mean" else int(n[3:]))
    err = np.array([[table[n][i]["absrel"] for n in names] for i in images])
    cost = np.array([np.mean([table[n][i]["t_dit"] if False else table[n][i]["t_total"] for i in images]) for n in names])
    base = names.index("mean")
    cost = cost / cost[base]
    print(f"\nResolution oracle (GT picks per image), relative cost per res: "
          + ", ".join(f"{n}={c:.2f}" for n, c in zip(names, cost)))
    best = err.min(1).mean()
    print(f"  fixed 640: {err[:, base].mean():.5f}; unconstrained per-image best: {best:.5f} "
          f"({(best / err[:, base].mean() - 1) * 100:+.2f}%), avg cost {cost[err.argmin(1)].mean():.2f}")
    for k, n in enumerate(names):
        print(f"  fixed {n}: {err[:, k].mean():.5f} ({(err[:, k].mean() / err[:, base].mean() - 1) * 100:+.2f}%), "
              f"best for {np.mean(err.argmin(1) == k) * 100:.0f}% of images")
    best_err, best_cost = None, None
    for lam in np.concatenate([[0], np.geomspace(1e-6, 1, 400)]):
        choice = (err + lam * cost[None]).argmin(1)
        c = cost[choice].mean()
        if c <= budget:
            e = err[np.arange(len(images)), choice].mean()
            if best_err is None or e < best_err:
                best_err, best_cost = e, c
    if best_err is not None:
        print(f"  budget {budget:.2f}x: oracle {best_err:.5f} "
              f"({(best_err / err[:, base].mean() - 1) * 100:+.2f}%), avg cost {best_cost:.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--ref", default="mean")
    p.add_argument("--budget", type=float, default=1.05)
    a = p.parse_args()
    table = load(a.runs)
    summary(table, a.ref)
    if "mean" in table and any(n.startswith("res") and n[3:].isdigit() for n in table):
        resolution_oracle(table, a.budget)


if __name__ == "__main__":
    main()
