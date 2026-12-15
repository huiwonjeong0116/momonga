"""Is the per-image selection bound of weight_bound.py predictable structure or just picking the luckier member?

Compares, with GT and least-squares AbsRel: best member per image / per group (DIODE scan, NYU scene) / per domain,
and per-group selection after shuffling the member labels independently per image (no-structure null, 200 draws).

Usage: python methods/analysis/selection/weight_bound_groups.py RUN_DIR/per_image.csv
"""
import csv
import sys

import numpy as np

rows = list(csv.DictReader(open(sys.argv[1])))
M = ["s2", "s2_flip", "s1", "s1_flip"]
POOLS = {"flip2": [0, 1], "stage2": [0, 2], "four": [0, 1, 2, 3]}
rng = np.random.default_rng(2025)
print("LS AbsRel change vs the first member (Stage 2 single)")
for dom in ["nyuv2", "diode_indoor", "diode_outdoor"]:
    x = [r for r in rows if r["domain"] == dom]
    L = np.array([[float(r[f"ls:single:{m}"]) for m in M] for r in x])
    g = np.array([r["group"] for r in x])
    per_group = lambda P: sum(P[g == k].sum(0).min() for k in set(g)) / len(x)
    for pool, idx in POOLS.items():
        P, first = L[:, idx], L[:, 0].mean()
        null = np.mean([per_group(rng.permuted(P, axis=1)) for _ in range(200)])
        share = [round(float((P.argmin(1) == j).mean()), 2) for j in range(len(idx))]
        print(f"{dom:13s} {pool:6s} groups={len(set(g)):3d} | per-image {100 * (P.min(1).mean() / first - 1):+6.2f}% | "
              f"per-group {100 * (per_group(P) / first - 1):+6.2f}% (shuffled-label null {100 * (null / first - 1):+6.2f}%) | "
              f"per-domain best single {100 * (P.mean(0).min() / first - 1):+6.2f}% | best-member share {share}")
