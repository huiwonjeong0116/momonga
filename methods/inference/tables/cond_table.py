"""Per-condition table of one run: AbsRel, delta1, change vs a reference condition (paired bootstrap 95% CI).
Reads metrics.csv only (no GPU).

Usage: python -m methods.inference.tables.cond_table RUN --ref res768
"""

from __future__ import annotations

import argparse
import csv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--ref", required=True)
    a = p.parse_args()
    import numpy as np

    d = {}
    for r in csv.DictReader(open(f"{a.run}/metrics.csv")):
        d.setdefault(r["condition"], {})[int(r["index"])] = (float(r["absrel"]), float(r["delta1"]), float(r["t_total"]))
    idx = sorted(d[a.ref])
    ref = np.array([d[a.ref][i] for i in idx])
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(idx), (5000, len(idx)))
    print(f"n={len(idx)}; ref={a.ref}")
    for c, v in d.items():
        x = np.array([v[i] for i in idx])
        b = (x[boot, 0].mean(1) / ref[boot, 0].mean(1) - 1) * 100
        lo, hi = np.percentile(b, [2.5, 97.5])
        sig = "better" if hi < 0 else "worse" if lo > 0 else ""
        print(f"{c:22s} AbsRel {x[:, 0].mean() * 100:6.3f}  d1 {x[:, 1].mean() * 100:6.2f}  "
              f"{(x[:, 0].mean() / ref[:, 0].mean() - 1) * 100:+7.2f}% [{lo:+6.2f}, {hi:+6.2f}] {sig:6s} "
              f"time {x[:, 2].mean() / ref[:, 2].mean():.2f}x", flush=True)


if __name__ == "__main__":
    main()
