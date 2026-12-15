"""Offline scoring for folder 16: the asymmetric pair picked in folder 15, on the evaluation images.

asym = one full-size Stage-2 pass + one smaller Stage-1 pass on the flipped input (uniform mean, second member
aligned to the first). Scored like folder 13 (reference = official baseline; official RANSAC seed 42, RANSAC seeds
0..19, least squares; paired bootstrap over groups), next to single, flip and the full-size pair s1flip, plus the
least-squares difference of asym to single and to s1flip.

Usage: python -m methods.analysis.selection.asym_eval --nyu-cond res640_c.rp130.s1.f --nyu-run <run dir> \
           --diode-cond res768_c.s1.f --diode-run <run dir> [--nyu-w 0.5] [--diode-w 0.5] [--workers 32]
"""

from __future__ import annotations

import argparse
import csv

import methods.analysis.comparisons.final_table as ft

eg, rs = ft.eg, ft.rs


def main():
    pa = argparse.ArgumentParser()
    for d in ("nyu", "diode"):
        pa.add_argument(f"--{d}-cond", required=True)
        pa.add_argument(f"--{d}-run", required=True)
        pa.add_argument(f"--{d}-w", type=float, default=0.5, help="weight of the second member, in tenths (0.5 = uniform mean)")
    pa.add_argument("--workers", type=int, default=32)
    pa.add_argument("--limit", type=int, default=None)
    a = pa.parse_args()
    from multiprocessing import Pool
    from pathlib import Path
    import numpy as np
    from methods.common import new_run, write_json

    eg.RUNS["nyuv2"].append(a.nyu_run.rstrip("/"))
    eg.RUNS["diode"].append(a.diode_run.rstrip("/"))
    cond = {"nyuv2": a.nyu_cond, "diode": a.diode_cond}
    tenths = {"nyuv2": round(a.nyu_w * 10), "diode": round(a.diode_w * 10)}
    for d, b in (("nyuv2", "res768"), ("diode", "res1024")):
        rs.METHODS[d] = {"official": ["official_s2025"], "single": [b], "flip": [b, f"{b}_flip"],
                         "s1flip": [b, f"{b}_wf0"],
                         # rs.work takes the uniform mean of the listed members after aligning each to the first, so
                         # repeating members gives first + w (align(second, first) - first) with w = tenths / 10
                         "asym": [b, cond[d]] if tenths[d] == 5 else [b] * (10 - tenths[d]) + [cond[d]] * tenths[d]}
    jobs = {}
    for d in eg.RUNS:
        rgb = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{eg.RUNS[d][0]}/metrics.csv"))}
        idx = sorted(rgb)
        if d == "diode":
            keep = {int(x) for x in Path(f"{eg.BASE}/data/test/diode_rest671.txt").read_text().split()}
            idx = [i for i in idx if i in keep]
        if a.limit:
            idx = idx[:: max(1, len(idx) // a.limit)][: a.limit]
        jobs[d] = [(i, rgb[i]) for i in idx]
    run_dir = new_run("asym_eval", {
        "script": "methods/analysis/selection/asym_eval.py", "source_runs": eg.RUNS, "methods": rs.METHODS,
        "indices": {d: [i for i, _ in j] for d, j in jobs.items()}, "inference": "none (saved predictions)",
        "reference": "official_s2025", "official_alignment": "ppd_ransac_log, random_state 42",
        "diagnostic_ransac_seeds": rs.SEEDS, "supplementary_alignment": "least squares in log space, same pixels",
        "bootstrap": "paired, groups (scan / scene), 5000, seed 2025"})
    print(f"RUN_DIR={run_dir}", flush=True)
    rows = []
    for d in eg.RUNS:
        with Pool(a.workers, eg.init, (d,)) as pool:
            for n, out in enumerate(pool.imap(rs.work, jobs[d], chunksize=2)):
                rows += out
                if (n + 1) % 100 == 0:
                    print(f"{d} [{n + 1}/{len(jobs[d])}]", flush=True)
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rs.FIELDS)
        w.writeheader()
        w.writerows(rows)
    ft.summarize(rows, run_dir / "summary.csv")
    rng = np.random.default_rng(2025)
    print("\nleast-squares difference of asym, in % of the official baseline AbsRel [group CI]; then in % of the other method")
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        x = {m: sorted((r for r in rows if r["domain"] == dom and r["method"] == m), key=lambda r: int(r["index"]))
             for m in ("official", "single", "s1flip", "asym")}
        v = {m: np.array([float(r["ls"]) for r in q]) for m, q in x.items()}
        groups = sorted({r["group"] for r in x["asym"]})
        members = [np.array([n for n, r in enumerate(x["asym"]) if r["group"] == g]) for g in groups]
        boot = [np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
        for other in ("single", "s1flip"):
            diff = lambda j: (v["asym"][j].mean() - v[other][j].mean()) / v["official"][j].mean() * 100  # noqa: E731
            lo, hi = np.percentile([diff(j) for j in boot], [2.5, 97.5])
            rel = lambda j: (v["asym"][j].mean() / v[other][j].mean() - 1) * 100  # noqa: E731
            rlo, rhi = np.percentile([rel(j) for j in boot], [2.5, 97.5])
            print(f"  {dom:13s} asym - {other:6s}: {diff(slice(None)):+6.2f} [{lo:+6.2f},{hi:+6.2f}] | "
                  f"{rel(slice(None)):+6.2f}% [{rlo:+6.2f},{rhi:+6.2f}]", flush=True)
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
