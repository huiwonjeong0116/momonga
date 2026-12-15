"""Uncertainty-guided adaptive test-time ensembling (offline, no GPU).

Cheap stage: ensemble of the views in --base (e.g. res768+res768_flip). Disagreement
u = mean |aligned view - ensemble| over the image (no ground truth). Images with u above a
threshold get the --extra views as well. The threshold is swept over quantiles of u; cost is
the summed relative time of the views actually run (from metrics.csv t_total, mean per view).
Also reports the Spearman correlation between u and the per-image AbsRel of the cheap stage.

Usage: python -m methods.inference.fusion.adaptive RUN --dataset nyuv2 --split train \
       --base res768,res768_flip --extra res896,res896_flip --ref res768
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--dataset", default="nyuv2")
    p.add_argument("--split", default="train")
    p.add_argument("--indices", default=None)
    p.add_argument("--base", required=True)
    p.add_argument("--extra", required=True)
    p.add_argument("--ref", required=True)
    a = p.parse_args()

    from pathlib import Path
    import numpy as np
    from scipy.stats import spearmanr
    from methods.inference import screen
    from methods.inference.ensemble import align, load

    screen.DATASET = a.dataset
    base, extra = a.base.split(","), a.extra.split(",")
    data = load(a.runs)
    times = defaultdict(list)
    for run in a.runs:
        for r in csv.DictReader(open(Path(run) / "metrics.csv")):
            if r["t_total"]:
                times[r["condition"]].append(float(r["t_total"]))
    cost = {k: float(np.mean(v)) for k, v in times.items()}
    idx = sorted(i for i, d in data.items() if set(base + extra + [a.ref]) <= set(d))
    if a.indices:
        wanted = {int(x) for x in Path(a.indices).read_text().split()}
        idx = [i for i in idx if i in wanted]
    ds = screen.gt_dataset(a.split)
    rows = []
    for i in idx:
        d = data[i]
        anchor = d[base[0]].astype(np.float32)
        views = [anchor] + [align(d[k].astype(np.float32), anchor) for k in base[1:]]
        cheap = np.mean(views, 0)
        u = float(np.mean([np.abs(v - cheap).mean() for v in views]))
        full = np.mean(views + [align(d[k].astype(np.float32), anchor) for k in extra], 0)
        item = ds[i]
        gt = item["depth_raw_linear"].squeeze().numpy()
        mask = item["valid_mask_raw"].squeeze().numpy().astype(bool)
        rows.append({"i": i, "u": u, "ref": screen.score(d[a.ref].astype(np.float32), gt, mask)["absrel"],
                     "cheap": screen.score(cheap, gt, mask)["absrel"],
                     "full": screen.score(full, gt, mask)["absrel"]})
    u = np.array([r["u"] for r in rows])
    ref, cheap, full = (np.array([r[k] for r in rows]) for k in ("ref", "cheap", "full"))
    c_ref, c_base, c_extra = cost[a.ref], sum(cost[k] for k in base), sum(cost[k] for k in extra)
    rho = spearmanr(u, cheap).correlation
    rho_gain = spearmanr(u, cheap - full).correlation
    print(f"n={len(rows)}; Spearman(u, AbsRel cheap) = {rho:+.3f}; Spearman(u, gain of extra) = {rho_gain:+.3f}")
    print(f"{'extra for top':>14s} {'AbsRel':>8s} {'vs ref %':>9s} {'cost x ref':>10s}")
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(rows), (5000, len(rows)))
    for frac in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
        thr = np.quantile(u, 1 - frac) if frac > 0 else np.inf
        use = u >= thr if frac > 0 else np.zeros(len(u), bool)
        v = np.where(use, full, cheap)
        b = (v[boot].mean(1) / ref[boot].mean(1) - 1) * 100
        c = (c_base + use.mean() * c_extra) / c_ref
        print(f"{frac:14.0%} {v.mean():8.5f} {(v.mean() / ref.mean() - 1) * 100:+9.2f} "
              f"[{np.percentile(b, 2.5):+.2f},{np.percentile(b, 97.5):+.2f}] {c:10.2f}")
    # same extra budget spent on random images (expected value)
    for frac in [0.2, 0.3, 0.5]:
        v = cheap * (1 - frac) + full * frac
        print(f"random {frac:7.0%} {v.mean():8.5f} {(v.mean() / ref.mean() - 1) * 100:+9.2f}")


if __name__ == "__main__":
    main()
