"""Significance of every row of the final table: Baseline vs single pass vs pair (no inference, saved per-image scores).

Per domain and method: mean AbsRel reduction against the official baseline (positive = better) under three scorings
(official RANSAC seed 42; per-image median over RANSAC seeds 0..19; least squares), the delta1 difference in points,
and the same reductions of the pair against the single pass. 95% intervals: paired bootstrap over groups
(scan / scene), 5000 draws, seed 2025.

Folder 30. The runs of 2026-12-15 are named final_table_<stamp>: this file was then called final_table.py and had
replaced the folder-13 script of that name, which asym_eval.py and asym_delta1.py import (restored since).

Usage: python -m methods.analysis.comparisons.final_significance
"""

from __future__ import annotations

from methods.common import ROOT as PROJECT_ROOT
import csv
import os

import numpy as np

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
BASE = f"{PROJECT_ROOT}/results/runs/hwjeong"
EVAL = {  # asym_eval runs: 'asym' is the pair named here
    "nyuv2": {"pair": f"{BASE}/asym_eval_20261214T185835.906234Z",      # 768 + 512 rp150 s1 flip, w 0.3
              "pair640": f"{BASE}/asym_eval_20261214T173955.682833Z"},  # 768 + 640 rp130 s1 flip, w 0.5
    "diode": {"pair": f"{BASE}/asym_eval_20261214T173955.682833Z"},     # 1024 + 640 s1 flip, w 0.5
}
DELTA1 = f"{BASE}/asym_delta1_20261214T190559.440850Z"
D1NAME = {("nyuv2", "pair"): "pair 512 rp150 w0.3", ("nyuv2", "pair640"): "pair 640 rp130 w0.5",
          ("diode", "pair"): "pair 640 w0.5"}
SEEDS = [f"off{k}" for k in range(20)]
MAXDIFF = [0.0]  # largest |official AbsRel difference| between the two sources


def load():
    """{dataset: {method: {index: row}}} with group, domain, ls, off42, seedmed, delta1."""
    out = {}
    for ds, runs in EVAL.items():
        out[ds] = {}
        for name, run in runs.items():
            for r in csv.DictReader(open(f"{run}/per_image.csv")):
                if r["dataset"] != ds:
                    continue
                m = {"asym": name, "s1flip": "pair768"}.get(r["method"], r["method"])
                if name != "pair" and m != name:  # flip (symmetric flip average) is kept from the 'pair' run
                    continue
                out[ds].setdefault(m, {})[int(r["index"])] = {
                    "group": r["group"], "domain": r["domain"], "ls": float(r["ls"]), "off42": float(r["off42"]),
                    "seedmed": float(np.median([float(r[s]) for s in SEEDS])),
                    "seeds": np.array([float(r[s]) for s in SEEDS])}
    d1 = {}
    for r in csv.DictReader(open(f"{DELTA1}/per_image.csv")):
        d1[(r["dataset"], r["config"], int(r["index"]))] = (float(r["absrel"]), float(r["delta1"]))
    for ds in out:
        for m, rows in out[ds].items():
            cfg = {"official": "official", "single": "single", "pair768": "s1flip"}.get(m) or D1NAME.get((ds, m))
            for i, row in rows.items():
                if cfg is None:  # flip: delta1 was not computed in the delta1 run
                    row["delta1"] = float("nan")
                    continue
                a, d = d1[(ds, cfg, i)]
                # the two runs build the weighted pair differently (repeated members vs explicit weight): equal up
                # to float rounding before the RANSAC alignment, so allow a small difference and report the largest
                MAXDIFF[0] = max(MAXDIFF[0], abs(a - row["off42"]))
                row["delta1"] = d
    return out


def main():
    from methods.common import new_run, write_json

    run = new_run("final_significance", {"script": "methods/analysis/comparisons/final_significance.py", "eval_runs": EVAL, "delta1_run": DELTA1,
                                  "bootstrap": "paired, groups (scan / scene), 5000, seed 2025",
                                  "inference": "none (saved per-image scores)"})
    print(f"RUN_DIR={run}", flush=True)
    data = load()
    print(f"largest per-image difference of official AbsRel between asym_eval and asym_delta1: {MAXDIFF[0]:.2e}")
    rows = []
    for ds, domains in (("nyuv2", ["nyuv2"]), ("diode", ["diode", "diode_indoor", "diode_outdoor"])):
        for dom in domains:
            idx = sorted(i for i, r in data[ds]["official"].items() if dom in (ds, r["domain"]))
            groups = sorted({data[ds]["official"][i]["group"] for i in idx})
            members = [np.array([k for k, i in enumerate(idx) if data[ds]["official"][i]["group"] == g]) for g in groups]
            rng = np.random.default_rng(2025)
            boot = [np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
            col = lambda m, k: np.array([data[ds][m][i][k] for i in idx])

            def red(a, b):  # reduction of b against a in %, with interval
                f = lambda j: 100 * (1 - b[j].mean() / a[j].mean())
                lo, hi = np.percentile([f(j) for j in boot], [2.5, 97.5])
                return f(np.arange(len(idx))), lo, hi

            def diff(a, b):  # b - a in points, with interval
                f = lambda j: 100 * (b[j].mean() - a[j].mean())
                lo, hi = np.percentile([f(j) for j in boot], [2.5, 97.5])
                return f(np.arange(len(idx))), lo, hi

            for m in [k for k in ("single", "flip", "pair", "pair640", "pair768") if k in data[ds]]:
                for ref in ("official", "single"):
                    if ref == m:
                        continue
                    row = {"domain": dom, "n": len(idx), "groups": len(groups), "method": m, "against": ref,
                           "absrel42": 100 * col(m, "off42").mean(), "delta1": 100 * col(m, "delta1").mean()}
                    for k in ("off42", "seedmed", "ls"):
                        row[k], row[k + "_lo"], row[k + "_hi"] = red(col(ref, k), col(m, k))
                    row["d1"], row["d1_lo"], row["d1_hi"] = diff(col(ref, "delta1"), col(m, "delta1"))
                    s_ref = np.stack([data[ds][ref][i]["seeds"] for i in idx]).mean(0)
                    s_m = np.stack([data[ds][m][i]["seeds"] for i in idx]).mean(0)
                    row["seeds_better"] = int((s_m < s_ref).sum())
                    sig = [row[k + "_lo"] > 0 for k in ("off42", "ls")]
                    row["verdict"] = "significant" if all(sig) else "depends on scoring" if any(sig) else "no difference"
                    rows.append(row)
            if dom in (ds, "diode"):
                b = data[ds]["official"]
                print(f"{dom}: baseline AbsRel {100 * col('official', 'off42').mean():.3f}%, delta1 "
                      f"{100 * col('official', 'delta1').mean():.3f}%  (n={len(idx)}, groups={len(groups)})")
    with (run / "final_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ci = lambda r, k: f"{r[k]:+6.2f} [{r[k + '_lo']:+6.2f}, {r[k + '_hi']:+6.2f}]"
    print(f"\n{'domain':14s} {'method':8s} {'vs':8s} {'AbsRel':>6s} {'d1':>6s} | official seed 42        | seed median             "
          f"| least squares           | seeds | delta1 diff (points)    | verdict")
    for r in rows:
        print(f"{r['domain']:14s} {r['method']:8s} {r['against']:8s} {r['absrel42']:6.3f} {r['delta1']:6.2f} | {ci(r, 'off42')} | "
              f"{ci(r, 'seedmed')} | {ci(r, 'ls')} | {r['seeds_better']:2d}/20 | {ci(r, 'd1')} | {r['verdict']}")
    write_json(run / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
