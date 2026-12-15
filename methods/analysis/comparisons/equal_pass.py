"""Pair against the flip average at the same number of forward passes (no inference, saved per-image scores).

Both methods run two passes. 'flip' is the symmetric average of the single pass and its prediction on the mirrored
input (same checkpoint, same input size). The pairs replace the second pass by the Stage-1 checkpoint on the mirrored
input at 768 / 640 / 512 (NYUv2) or 1024 / 640 (DIODE). Reported: mean AbsRel reduction of the pair against the flip
average (positive = pair better), official scoring (RANSAC seed 42) and least squares, with a 95% interval from the
paired bootstrap over groups (scan / scene), 5000 draws, seed 2025 — the same draw as final_significance.py.

Usage: python -m methods.analysis.comparisons.equal_pass
"""

from __future__ import annotations

import csv

import numpy as np

from methods.analysis.comparisons import final_significance as fs

DOMAINS = {"nyuv2": ["nyuv2"], "diode": ["diode", "diode_indoor", "diode_outdoor"]}
PAIRS = ("pair768", "pair640", "pair")  # second pass at full size, 640, and the final (NYUv2 512 / DIODE 640)


def main():
    from methods.common import new_run, write_json

    run = new_run("equal_pass", {"script": "methods/analysis/comparisons/equal_pass.py", "eval_runs": fs.EVAL, "bootstrap": 5000,
                                 "bootstrap_seed": 2025, "unit": "scan / scene", "reference": "flip"})
    data, rows = fs.load(), []
    for ds, doms in DOMAINS.items():
        for dom in doms:
            idx = sorted(i for i, r in data[ds]["official"].items() if dom in (ds, r["domain"]))
            group = [data[ds]["official"][i]["group"] for i in idx]
            members = [np.array([k for k, g in enumerate(group) if g == name]) for name in sorted(set(group))]
            rng = np.random.default_rng(2025)
            boot = [np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
                    for _ in range(5000)]
            for m in [p for p in PAIRS if p in data[ds]]:
                for k in ("off42", "ls"):
                    a = np.array([data[ds]["flip"][i][k] for i in idx])
                    b = np.array([data[ds][m][i][k] for i in idx])
                    red = lambda j: 100 * (1 - b[j].mean() / a[j].mean())
                    lo, hi = np.percentile([red(j) for j in boot], [2.5, 97.5])
                    rows.append({"domain": dom, "images": len(idx), "groups": len(members), "pair": m, "scoring": k,
                                 "flip_absrel": a.mean(), "pair_absrel": b.mean(),
                                 "reduction_vs_flip": red(np.arange(len(idx))), "lo": lo, "hi": hi})
                    r = rows[-1]
                    print(f"{dom:14s} {m:8s} {k:6s} flip {100 * r['flip_absrel']:.3f}%  pair {100 * r['pair_absrel']:.3f}%"
                          f"  {r['reduction_vs_flip']:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]", flush=True)
    with open(run / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_json(run / "status.json", {"status": "complete", "rows": len(rows)})
    print(f"RUN_DIR={run}")


if __name__ == "__main__":
    main()
