"""(ensemble.py with condition names that contain "-" parsed correctly.)
Offline combinations of saved raw predictions (no GPU): ensembles, frequency merging,
self-selection. Every member is first aligned to the first member of the expression by a
least-squares affine map in the raw output space (Marigold-style test-time ensembling).

Expressions (members = condition names saved in the given runs):
  A                      a single condition
  mean(A+B+...)          mean of aligned members
  median(A+B+...)        per-pixel median of aligned members
  freq(A,B,S)            low frequencies of A + high frequencies of B (Gaussian sigma S px at
                         the original resolution; Miangoleh et al. 2021 style base/detail merge)
  pick(A+B+...)          per image, the member closest (mean |.|) to the aligned median of all
                         members; no ground truth used
Usage: python -m methods.inference.fusion.ensemble2 --dataset nyuv2 --split train RUN [RUN...] --ref A
       --exprs "res768;mean(res768+res768_flip)"
Metrics: official PPD log RANSAC; change vs --ref with a paired bootstrap 95% CI (5000).
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path

os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")


def split_top(s, sep):
    out, depth, cur = [], 0, ""
    for ch in s:
        depth += ch == "("
        depth -= ch == ")"
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return out + [cur]


def align(p, ref):
    import numpy as np

    A = np.stack([p.ravel(), np.ones(p.size)], 1).astype(np.float64)
    (a, b), *_ = np.linalg.lstsq(A, ref.ravel().astype(np.float64), rcond=None)
    return (a * p + b).astype(np.float32)


def evaluate(expr, preds):
    import numpy as np
    from scipy.ndimage import gaussian_filter

    m = re.fullmatch(r"(\w+)\((.*)\)", expr)
    if not m:
        return preds[expr].astype(np.float32)
    op, body = m.groups()
    if op == "freq":
        a, b, s = split_top(body, ",")
        low, high = evaluate(a, preds), evaluate(b, preds)
        high = align(high, low)
        s = float(s)
        return gaussian_filter(low, s) + high - gaussian_filter(high, s)
    members = [evaluate(e, preds) for e in split_top(body, "+")]
    stack = np.stack([members[0]] + [align(x, members[0]) for x in members[1:]])
    if op == "mean":
        return stack.mean(0)
    if op == "median":
        return np.median(stack, 0)
    if op == "pick":
        med = np.median(stack, 0)
        return stack[int(np.argmin(np.abs(stack - med).mean(axis=(1, 2))))]
    raise ValueError(op)


def load(runs):
    """{index: {condition: pred}} from the predictions folders; later runs do not override."""
    import numpy as np

    data = {}
    for run in runs:
        for f in sorted(Path(run, "predictions").glob("*.npz")):
            z = np.load(f)
            d = data.setdefault(int(f.stem), {})
            for k in z.files:
                if k != "channels":
                    d.setdefault(k, z[k])
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--dataset", choices=["nyuv2", "diode"], default="nyuv2")
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--indices", default=None, help="file with one index per line (default: all common)")
    p.add_argument("--ref", required=True)
    p.add_argument("--exprs", required=True, help="';'-separated expressions")
    p.add_argument("--out", default=None, help="csv of per-image metrics")
    a = p.parse_args()

    import numpy as np
    from methods.inference import screen

    screen.DATASET = a.dataset
    exprs = list(dict.fromkeys([a.ref] + [e.strip() for e in a.exprs.split(";") if e.strip()]))
    data = load(a.runs)
    names = set(re.findall(r"[A-Za-z][\w-]*", ";".join(exprs))) - {"mean", "median", "freq", "pick"}
    idx = sorted(i for i, d in data.items() if names <= set(d))
    if a.indices:
        wanted = {int(x) for x in Path(a.indices).read_text().split()}
        idx = [i for i in idx if i in wanted]
    ds = screen.gt_dataset(a.split)
    res = {e: {} for e in exprs}
    for i in idx:
        item = ds[i]
        gt = item["depth_raw_linear"].squeeze().numpy()
        mask = item["valid_mask_raw"].squeeze().numpy().astype(bool)
        for e in exprs:
            res[e][i] = screen.score(evaluate(e, data[i]), gt, mask)
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "expr", "absrel", "delta1", "rmse"])
            for e in exprs:
                for i in idx:
                    w.writerow([i, e, res[e][i]["absrel"], res[e][i]["delta1"], res[e][i]["rmse"]])
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(idx), (5000, len(idx)))
    ref = {k: np.array([res[a.ref][i][k] for i in idx]) for k in ("absrel", "rmse", "delta1")}
    print(f"n={len(idx)} images; ref = {a.ref}; change = (expr/ref - 1) in %, paired bootstrap 95% CI")
    print(f"{'expression':58s} {'AbsRel':>8s} {'dAbsRel% [CI]':>22s} {'delta1':>7s} {'dRMSE% [CI]':>22s}")
    for e in exprs:
        v = {k: np.array([res[e][i][k] for i in idx]) for k in ("absrel", "rmse", "delta1")}
        cells = []
        for k in ("absrel", "rmse"):
            b = (v[k][boot].mean(1) / ref[k][boot].mean(1) - 1) * 100
            cells.append(f"{(v[k].mean() / ref[k].mean() - 1) * 100:+6.2f} [{np.percentile(b, 2.5):+6.2f},"
                         f"{np.percentile(b, 97.5):+6.2f}]")
        print(f"{e[:58]:58s} {v['absrel'].mean():8.5f} {cells[0]:>22s} {v['delta1'].mean():7.4f} {cells[1]:>22s}",
              flush=True)


if __name__ == "__main__":
    main()
