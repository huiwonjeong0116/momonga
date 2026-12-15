"""Offline (CPU, no inference): one table for the main configurations, same reference, same images, three scorings.

Reference = the official baseline prediction (official_s2025). Every configuration is scored on the evaluation images
(NYUv2 test 654, DIODE rest 671) with (1) the official RANSAC alignment, seed 42, (2) the same alignment with RANSAC
seeds 0..19 (diagnostic, folder 10), (3) the least-squares alignment. Paired bootstrap over groups (DIODE scan, NYU
scene), 5000 resamples, seed 2025. AbsRel only.

Usage: python -m methods.analysis.comparisons.final_table [--workers 32] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.ensemble.ensemble_gain as eg  # noqa: E402
import methods.analysis.diagnostics.ransac_stability as rs  # noqa: E402

R = f"{eg.BASE}/results/runs/mskim"
# the official runs go last: only official_s2025 is new there (keys already loaded are kept)
eg.RUNS = {"nyuv2": [*eg.RUNS["nyuv2"], f"{R}/explore7_nyuv2_test_20261211T124445.943530Z",
                     f"{R}/screen_4bit_test_20261205T073358.306225Z"],
           "diode": [*eg.RUNS["diode"], f"{R}/screen_diode_4bit_test_20261205T103835.244175Z"]}


def four(b, s1=("_wi0", "_wf0")):
    return [b, f"{b}_flip", f"{b}{s1[0]}", f"{b}{s1[1]}"]


rs.METHODS = {
    "nyuv2": {"official": ["official_s2025"], "single": ["res768"], "small": ["res640_rp130"],
              "flip": ["res768", "res768_flip"], "s1flip": ["res768", "res768_wf0"], "four": four("res768"),
              "four896": four("res896", ("_c.s1", "_c.s1.f"))},
    "diode": {"official": ["official_s2025"], "single": ["res1024"], "rope87": ["res1024_rp87"],
              "flip": ["res1024", "res1024_flip"], "s1flip": ["res1024", "res1024_wf0"], "four": four("res1024")},
}
S = [f"off{s}" for s in rs.SEEDS]


def summarize(rows, out):
    import numpy as np

    rng = np.random.default_rng(2025)
    table = []
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        a = {}
        for m in rs.METHODS[dom.split("_")[0]]:
            x = sorted((r for r in rows if r["domain"] == dom and r["method"] == m), key=lambda r: int(r["index"]))
            a[m] = {"ls": np.array([float(r["ls"]) for r in x]), "o42": np.array([float(r["off42"]) for r in x]),
                    "o": np.array([[float(r[k]) for k in S] for r in x])}
            groups = sorted({r["group"] for r in x})
            members = [np.array([n for n, r in enumerate(x) if r["group"] == g]) for g in groups]
        boot = [np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
        b = a["official"]
        bm = np.median(b["o"], 1)
        print(f"\n{dom}: n={len(bm)}, groups={len(groups)} | method: AbsRel seed42 / LS | change vs official: seed42 | "
              f"20 seeds median [min,max] negative | per-image seed median [group CI] | LS [group CI] (groups better)")
        for m, v in a.items():
            ch = (v["o"].mean(0) / b["o"].mean(0) - 1) * 100
            vm = np.median(v["o"], 1)
            row = {"domain": dom, "method": m, "n": len(bm), "groups": len(groups), "absrel42": v["o42"].mean(),
                   "absrel_ls": v["ls"].mean(), "change42": (v["o42"].mean() / b["o42"].mean() - 1) * 100,
                   "seeds_median": float(np.median(ch)), "seeds_min": ch.min(), "seeds_max": ch.max(),
                   "seeds_negative": int((ch < 0).sum()), "seed_std_pct": v["o"].mean(0).std(ddof=1) / v["o"].mean() * 100}
            for name, u, w in (("imgmed", vm, bm), ("ls", v["ls"], b["ls"])):
                row[name] = (u.mean() / w.mean() - 1) * 100
                row[f"{name}_lo"], row[f"{name}_hi"] = np.percentile(
                    [(u[j].mean() / w[j].mean() - 1) * 100 for j in boot], [2.5, 97.5])
            row["ls_groups_better"] = sum(v["ls"][g].mean() < b["ls"][g].mean() for g in members)
            table.append(row)
            print(f"  {m:8s} {row['absrel42']:.5f} / {row['absrel_ls']:.5f} | {row['change42']:+6.2f}% | "
                  f"{row['seeds_median']:+6.2f}% [{row['seeds_min']:+6.2f},{row['seeds_max']:+6.2f}] {row['seeds_negative']:2d}/20 | "
                  f"{row['imgmed']:+6.2f}% [{row['imgmed_lo']:+6.2f},{row['imgmed_hi']:+6.2f}] | "
                  f"{row['ls']:+6.2f}% [{row['ls_lo']:+6.2f},{row['ls_hi']:+6.2f}] ({row['ls_groups_better']}/{len(groups)})",
                  flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=32)
    pa.add_argument("--limit", type=int, default=None)
    a = pa.parse_args()
    import glob
    from multiprocessing import Pool
    from pathlib import Path
    from methods.common import new_run, write_json

    eg.RUNS = {d: [glob.glob(p)[0] for p in runs] for d, runs in eg.RUNS.items()}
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
    run_dir = new_run("final_table", {
        "script": "methods/analysis/comparisons/final_table.py", "source_runs": eg.RUNS, "methods": rs.METHODS,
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
    summarize(rows, run_dir / "summary.csv")
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
