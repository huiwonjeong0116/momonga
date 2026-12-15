"""Compare the `asym` method of several asym_eval runs on the same evaluation images (CPU, reads per_image.csv only).

For each domain: AbsRel change of every run's asym vs `single` (least squares and per-image median over the 20
RANSAC seeds), and the least-squares difference of each run to the first run, in % of single. Paired bootstrap over
groups (DIODE scan, NYU scene), 5000 resamples, seed 2025.

Usage: python -m methods.analysis.selection.asym_compare name=RUN_DIR [name=RUN_DIR ...]
"""

from __future__ import annotations

import csv
import sys

import numpy as np

S = [f"off{s}" for s in range(20)]


def load(run):
    out = {}
    for r in csv.DictReader(open(f"{run}/per_image.csv")):
        if r["method"] in ("single", "asym"):
            out[r["domain"], r["method"], int(r["index"])] = (r["group"], float(r["ls"]), float(np.median([float(r[k]) for k in S])))
    return out


def main():
    runs = dict(a.split("=", 1) for a in sys.argv[1:])
    data = {n: load(r) for n, r in runs.items()}
    first = next(iter(runs))
    rng = np.random.default_rng(2025)
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        idx = sorted(i for d, m, i in data[first] if d == dom and m == "asym")
        group = [data[first][dom, "asym", i][0] for i in idx]
        groups = sorted(set(group))
        members = [np.array([n for n, g in enumerate(group) if g == q]) for q in groups]
        boot = [np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
        v = {(n, m): np.array([data[n][dom, m, i][1:] for i in idx]) for n in runs for m in ("single", "asym")}
        base = v[first, "single"]
        print(f"\n{dom}: n={len(idx)}, groups={len(groups)} | asym vs single: LS [group CI] | per-image seed median [group CI] | LS difference to {first} in pp")
        for n in runs:
            cells = []
            for k in (0, 1):
                f = lambda j: (v[n, "asym"][j, k].mean() / base[j, k].mean() - 1) * 100  # noqa: E731
                lo, hi = np.percentile([f(j) for j in boot], [2.5, 97.5])
                cells.append(f"{f(slice(None)):+6.2f}% [{lo:+6.2f},{hi:+6.2f}]")
            d = lambda j: (v[n, "asym"][j, 0].mean() - v[first, "asym"][j, 0].mean()) / base[j, 0].mean() * 100  # noqa: E731
            lo, hi = np.percentile([d(j) for j in boot], [2.5, 97.5])
            print(f"  {n:12s} {cells[0]} | {cells[1]} | {d(slice(None)):+5.2f} [{lo:+5.2f},{hi:+5.2f}]", flush=True)


if __name__ == "__main__":
    main()
