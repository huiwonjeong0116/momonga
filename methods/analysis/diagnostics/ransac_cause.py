"""Offline (CPU, no inference): why does the official RANSAC alignment depend on its random seed?

Part A (all evaluation images, base = one Stage-2 pass): per image, the RANSAC residual threshold (sklearn default:
median absolute deviation of the GT log depth on the evaluation pixels), the RMS log error after least-squares
alignment, their ratio, and the number of trials / inlier ratio of the official seed-42 fit. Compared with the
per-image seed spread measured in folder 10.
Part B (DIODE outdoor, base, seeds 0..4): same scoring with stop_probability 1.0 instead of the default 0.99
(about 8x more trials at the same inlier ratio). Diagnostic only; settings are changed on the live estimator object.

Usage: python -m methods.analysis.diagnostics.ransac_cause [--workers 32] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.ensemble.ensemble_gain as eg  # noqa: E402

SPREAD_RUN = f"{eg.BASE}/results/runs/hwjeong/ransac_stability_20261214T150716.292644Z/per_image.csv"
BASE_MEMBER = {"nyuv2": "res768", "diode": "res1024"}
SEEDS_B = list(range(5))
FIELDS = ["dataset", "domain", "index", "rgb", "thr", "sigma", "ratio", "ls_inlier", "trials42", "inlier42", "off42",
          "ls", *[f"long{s}" for s in SEEDS_B], *[f"trials_long{s}" for s in SEEDS_B]]


def work(job):
    import numpy as np
    from evaluation.depth import eval as official
    from evaluation.src.util.alignment import depth2log_space

    i, rgb = job
    dataset, screen = eg.G["dataset"], eg.G["screen"]
    b = BASE_MEMBER[dataset]
    for run in eg.RUNS[dataset]:
        f = f"{run}/predictions/{i:04d}.npz"
        if os.path.exists(f) and b in (z := np.load(f)).files:
            pred = z[b].astype(np.float32)
            break
    it = eg.G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    ls, e = eg.ls_fit(pred, gt, mask, dataset)
    g, m, _ = official._resize_for_ppd_protocol(gt, mask, pred, dataset)
    m = official._apply_diode_gradient_filter(g, official._apply_ppd_mask(g, m, dataset), dataset)
    gl, pos = depth2log_space(g, return_mask=True)
    y = gl[m & pos].astype(np.float64)
    thr = float(np.median(np.abs(y - np.median(y))))
    sigma = float(np.sqrt(np.mean(e**2)))
    rs = official._PPD_RANSAC
    rs.set_params(random_state=42, stop_probability=0.99)
    off42 = screen.score(pred, gt, mask)["absrel"]
    outdoor = dataset == "diode" and "indoors" not in rgb
    row = {"dataset": dataset, "index": i, "rgb": rgb, "thr": thr, "sigma": sigma, "ratio": sigma / thr,
           "domain": dataset if dataset == "nyuv2" else f"diode_{'outdoor' if outdoor else 'indoor'}",
           "ls_inlier": float(np.mean(np.abs(e) < thr)), "trials42": rs.n_trials_,
           "inlier42": float(rs.inlier_mask_.mean()), "off42": off42, "ls": ls}
    if outdoor:
        for s in SEEDS_B:
            rs.set_params(random_state=s, stop_probability=1.0)
            row[f"long{s}"] = screen.score(pred, gt, mask)["absrel"]
            row[f"trials_long{s}"] = rs.n_trials_
    rs.set_params(random_state=42, stop_probability=0.99)
    return row


def summarize(rows, out):
    import numpy as np
    from scipy.stats import rankdata, spearmanr

    seeds20 = [f"off{s}" for s in range(20)]
    ref = {(r["dataset"], int(r["index"])): np.array([float(r[k]) for k in seeds20])
           for r in csv.DictReader(open(SPREAD_RUN)) if r["method"] == "base"}
    lines = []
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        x = [r for r in rows if r["domain"] == dom]
        o = np.array([ref[r["dataset"], r["index"]] for r in x])
        spread = (o.max(1) - o.min(1)) / np.median(o, 1)
        a = {k: np.array([float(r[k]) for r in x]) for k in ("thr", "sigma", "ratio", "ls_inlier", "trials42", "inlier42")}
        rk = {k: rankdata(v) for k, v in {**a, "spread": spread}.items()}
        res = lambda u, v: u - np.polyval(np.polyfit(v, u, 1), v)  # noqa: E731
        partial = np.corrcoef(res(rk["spread"], rk["sigma"]), res(rk["thr"], rk["sigma"]))[0, 1]
        un = spread > 0.10
        lines.append(f"\n{dom}: n={len(x)}, unstable (20-seed range > 10% of median) {un.sum()}")
        lines.append("  Spearman of seed spread with: " + ", ".join(
            f"{k} {spearmanr(spread, a[k])[0]:+.3f}" for k in a) + f" | partial with thr given sigma {partial:+.3f}")
        for k in a:
            lines.append(f"  {k:9s} median: all {np.median(a[k]):.4f} | stable {np.median(a[k][~un]):.4f} | "
                         f"unstable {np.median(a[k][un]):.4f} | spread>50% {np.median(a[k][spread > 0.5]):.4f}")
        q = np.quantile(a["ratio"], [0.25, 0.5, 0.75])
        lines.append("  unstable share by quartile of sigma/thr: " + ", ".join(
            f"{un[c].mean() * 100:.0f}%" for c in (a["ratio"] <= q[0], (a["ratio"] > q[0]) & (a["ratio"] <= q[1]),
                                                   (a["ratio"] > q[1]) & (a["ratio"] <= q[2]), a["ratio"] > q[2])))
        if dom == "diode_outdoor" and all(x[0].get(f"long{s}") not in (None, "") for s in SEEDS_B):
            d5 = o[:, SEEDS_B]
            l5 = np.array([[float(r[f"long{s}"]) for s in SEEDS_B] for r in x])
            tr = np.array([[float(r[f"trials_long{s}"]) for s in SEEDS_B] for r in x])
            for name, v in (("default stop_probability 0.99", d5), ("stop_probability 1.0", l5)):
                sp = (v.max(1) - v.min(1)) / np.median(v, 1)
                mean = v.mean(0)
                lines.append(f"  part B, seeds 0-4, {name}: unstable images {(sp > 0.10).sum()}, spread>50% {(sp > 0.5).sum()}, "
                             f"mean AbsRel per seed {np.round(mean, 5).tolist()}, std {mean.std(ddof=1) / mean.mean() * 100:.2f}%")
            lines.append(f"  part B trials: default seed 42 median {np.median(a['trials42']):.0f}, long median {np.median(tr):.0f}")
            w = np.argsort(-(d5.max(1) - d5.min(1)))[:6]
            lines.append("  part B largest default ranges (index: default min-max | long min-max | LS): " + "; ".join(
                f"{x[j]['index']}: {d5[j].min():.3f}-{d5[j].max():.3f} | {l5[j].min():.3f}-{l5[j].max():.3f} | {float(x[j]['ls']):.3f}" for j in w))
    text = "\n".join(lines)
    print(text, flush=True)
    open(out, "w").write(text + "\n")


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
        if a.limit:
            idx = idx[:: max(1, len(idx) // a.limit)][: a.limit]
        jobs[d] = [(i, rgb[i]) for i in idx]
    run_dir = new_run("ransac_cause", {
        "script": "methods/analysis/diagnostics/ransac_cause.py", "source_runs": eg.RUNS, "member": BASE_MEMBER,
        "spread_source": SPREAD_RUN, "indices": {d: [i for i, _ in j] for d, j in jobs.items()},
        "inference": "none (saved predictions)", "official_alignment": "ppd_ransac_log, random_state 42",
        "part_b": {"domain": "diode_outdoor", "seeds": SEEDS_B, "stop_probability": 1.0}})
    print(f"RUN_DIR={run_dir}", flush=True)
    rows = []
    for d in eg.RUNS:
        with Pool(a.workers, eg.init, (d,)) as pool:
            for n, r in enumerate(pool.imap(work, jobs[d], chunksize=2)):
                rows.append(r)
                if (n + 1) % 100 == 0:
                    print(f"{d} [{n + 1}/{len(jobs[d])}]", flush=True)
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    summarize(rows, run_dir / "summary.txt")
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
