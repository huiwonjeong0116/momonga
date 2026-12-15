"""Offline (CPU, no inference): how much does the official RANSAC alignment move the reported AbsRel?

The official alignment (upstream evaluation/depth/eval.py) is sklearn RANSACRegressor(max_trials=1000,
random_state=42). This diagnostic re-scores saved evaluation-set predictions with the same code and only the RANSAC
random_state changed (0..19), next to the official seed 42 and the least-squares alignment. The seed is set on the
live estimator object at run time; upstream files are not edited. Official results remain the seed-42 values.

Methods (as in folder 09): base = one Stage-2 pass, flip, s1flip, four.
Images: NYUv2 test 654, DIODE rest 671.

Usage: python -m methods.analysis.diagnostics.ransac_stability [--workers 32] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.ensemble.ensemble_gain as eg  # noqa: E402

OFFICIAL_SEED = 42
SEEDS = list(range(20))


def methods_for(b):
    f, s1, f1 = f"{b}_flip", f"{b}_wi0", f"{b}_wf0"
    return {"base": [b], "flip": [b, f], "s1flip": [b, f1], "four": [b, f, s1, f1]}


METHODS = {"nyuv2": methods_for("res768"), "diode": methods_for("res1024")}
FIELDS = ["dataset", "domain", "group", "index", "rgb", "method", "ls", "off42", *[f"off{s}" for s in SEEDS]]


def work(job):
    import numpy as np
    from evaluation.depth import eval as official
    from methods.inference.ensemble import align

    i, rgb = job
    dataset, screen = eg.G["dataset"], eg.G["screen"]
    preds = {}
    for run in eg.RUNS[dataset]:
        f = f"{run}/predictions/{i:04d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            preds.update({k: z[k].astype(np.float32) for k in z.files if k not in preds})
    it = eg.G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    parts = rgb.split("/")
    rows = []
    for name, ms in METHODS[dataset].items():
        p = np.mean([preds[ms[0]]] + [align(preds[m], preds[ms[0]]) for m in ms[1:]], 0)
        row = {"dataset": dataset, "index": i, "rgb": rgb, "method": name, "ls": eg.ls_fit(p, gt, mask, dataset)[0],
               "domain": dataset if dataset == "nyuv2" else f"diode_{'indoor' if 'indoors' in rgb else 'outdoor'}",
               "group": "/".join(parts[:3]) if dataset == "diode" else parts[1]}
        for seed in (OFFICIAL_SEED, *SEEDS):
            official._PPD_RANSAC.set_params(random_state=seed)
            row[f"off{seed}"] = screen.score(p, gt, mask)["absrel"]
        official._PPD_RANSAC.set_params(random_state=OFFICIAL_SEED)
        rows.append(row)
    return rows


def summarize(rows, out):
    import numpy as np

    table = []
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        a = {}
        for m in METHODS["nyuv2"]:
            x = sorted((r for r in rows if r["domain"] == dom and r["method"] == m), key=lambda r: int(r["index"]))
            a[m] = {"idx": [r["index"] for r in x], "ls": np.array([float(r["ls"]) for r in x]),
                    "o42": np.array([float(r["off42"]) for r in x]),
                    "o": np.array([[float(r[f"off{s}"]) for s in SEEDS] for r in x])}  # images x seeds
        base = a["base"]
        spread = (base["o"].max(1) - base["o"].min(1)) / np.median(base["o"], 1)
        stable = spread <= 0.10
        print(f"\n{dom}: n={len(stable)}, images with unstable base alignment (range > 10% of median): {(~stable).sum()}")
        for m, v in a.items():
            means = v["o"].mean(0)
            change = (means / base["o"].mean(0) - 1) * 100  # same seed for method and base
            var = v["o"].var(1)
            order = np.argsort(-var)
            n80 = int(np.searchsorted(np.cumsum(var[order]) / max(var.sum(), 1e-30), 0.80) + 1)
            row = {"domain": dom, "method": m, "n": len(stable), "off42": v["o42"].mean(), "ls": v["ls"].mean(),
                   "seed_mean": means.mean(), "seed_std": means.std(ddof=1), "seed_cv_pct": means.std(ddof=1) / means.mean() * 100,
                   "seed_min": means.min(), "seed_max": means.max(), "images_for_80pct_var": n80,
                   "change42_pct": (v["o42"].mean() / base["o42"].mean() - 1) * 100,
                   "change_ls_pct": (v["ls"].mean() / base["ls"].mean() - 1) * 100,
                   "change_seed_median_pct": float(np.median(change)), "change_seed_min_pct": change.min(),
                   "change_seed_max_pct": change.max(), "seeds_negative": int((change < 0).sum()),
                   "n_stable": int(stable.sum()),
                   "change42_stable_pct": (v["o42"][stable].mean() / base["o42"][stable].mean() - 1) * 100,
                   "change_ls_stable_pct": (v["ls"][stable].mean() / base["ls"][stable].mean() - 1) * 100}
            table.append(row)
            print(f"  {m:6s} AbsRel seed42 {row['off42']:.5f} | 20 seeds mean {row['seed_mean']:.5f} std {row['seed_cv_pct']:5.2f}% "
                  f"range [{row['seed_min']:.5f},{row['seed_max']:.5f}] | 80% of variance from {n80} images | "
                  f"change vs base: seed42 {row['change42_pct']:+6.2f}%, seeds median {row['change_seed_median_pct']:+6.2f}% "
                  f"[{row['change_seed_min_pct']:+6.2f},{row['change_seed_max_pct']:+6.2f}] negative {row['seeds_negative']}/20, "
                  f"LS {row['change_ls_pct']:+6.2f}% | stable images only (n={row['n_stable']}): seed42 "
                  f"{row['change42_stable_pct']:+6.2f}%, LS {row['change_ls_stable_pct']:+6.2f}%", flush=True)
            top = order[:5]
            print("         most seed-sensitive images (index: min / median / max over seeds, LS):",
                  "; ".join(f"{v['idx'][j]}: {v['o'][j].min():.3f} / {np.median(v['o'][j]):.3f} / {v['o'][j].max():.3f}, "
                            f"{v['ls'][j]:.3f}" for j in top if var[j] > 0), flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=32)
    pa.add_argument("--limit", type=int, default=None)
    a = pa.parse_args()
    from multiprocessing import Pool
    from pathlib import Path
    from methods.common import new_run, write_json

    jobs = {}
    for d in eg.RUNS:
        rgb = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{eg.RUNS[d][0]}/metrics.csv"))}
        idx = sorted(rgb)
        if d == "diode":
            keep = {int(x) for x in Path(f"{eg.BASE}/data/test/diode_rest671.txt").read_text().split()}
            idx = [i for i in idx if i in keep]
        if a.limit:  # spread over the split so that every domain appears
            idx = idx[:: max(1, len(idx) // a.limit)][: a.limit]
        jobs[d] = [(i, rgb[i]) for i in idx]
    run_dir = new_run("ransac_stability", {
        "script": "methods/analysis/diagnostics/ransac_stability.py", "source_runs": eg.RUNS, "methods": METHODS,
        "indices": {d: [i for i, _ in j] for d, j in jobs.items()}, "inference": "none (saved predictions)",
        "official_alignment": "ppd_ransac_log, random_state 42", "diagnostic_ransac_seeds": SEEDS,
        "supplementary_alignment": "least squares in log space, same pixels"})
    print(f"RUN_DIR={run_dir}", flush=True)
    rows = []
    for d in eg.RUNS:
        with Pool(a.workers, eg.init, (d,)) as pool:
            for n, out in enumerate(pool.imap(work, jobs[d], chunksize=2)):
                rows += out
                if (n + 1) % 100 == 0:
                    print(f"{d} [{n + 1}/{len(jobs[d])}]", flush=True)
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    summarize(rows, run_dir / "summary.csv")
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
