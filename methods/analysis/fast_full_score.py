"""Folder 32: accuracy of the faster implementation on every evaluation image (CPU, saved predictions).

pair_latency_fast.py --eval-all saved the two members of the fast pair (LoRA merged, compiled) for NYUv2 test 654 and
DIODE rest 671. They are scored here next to the plain NF4 predictions the final table was built on, with the same
code: official PPD log RANSAC (seed 42) AbsRel and delta1, and the least-squares AbsRel as a diagnostic. Reference =
the official baseline prediction (official_s2025). 95% intervals: paired bootstrap over groups (scan / scene), 5000
draws, seed 2025, drawn as in final_significance.py so the plain rows reproduce folder 30.

Methods: official | plain single, plain pair | fast single, fast pair (closed-form alignment, as timed) |
fast pair lstsq (same members, np.linalg.lstsq alignment).

Usage: python -m methods.analysis.fast_full_score --nyu-run RUN_DIR --diode-run RUN_DIR [--workers 32]
"""

from __future__ import annotations

import argparse
import csv
import os

from methods.analysis.summary import summarize

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.comparisons.final_table as ft  # noqa: E402  (adds the runs that hold official_s2025 to eg.RUNS)
from methods.analysis.selection.asym_pairs import run_with  # noqa: E402

eg = ft.eg
CFG = {"nyuv2": ("res768", "res512_c.rp150.s1.f", 0.3), "diode": ("res1024", "res640_c.s1.f", 0.5)}
FAST = {}



def align_cf(p, ref):  # as in pair_latency_fast.py --cf
    import numpy as np

    x, y = p.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    xm, ym = x.mean(), y.mean()
    x -= xm
    s = float(x @ (y - ym) / (x @ x))
    return (s * p + (ym - s * xm)).astype(np.float32)


def work(job):
    import numpy as np
    from methods.inference.ensemble import align

    i, rgb = job
    d, screen = eg.G["dataset"], eg.G["screen"]
    preds = {}
    for run in eg.RUNS[d]:
        f = f"{run}/predictions/{i:04d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            preds.update({k: z[k].astype(np.float32) for k in z.files if k not in preds})
    z = np.load(f"{FAST[d]}/predictions/{i:04d}.npz")
    a, b, w = CFG[d]
    f0, f1 = z[a].astype(np.float32), z[b].astype(np.float32)
    p0, p1 = preds[a], preds[b]
    cand = {"official": preds["official_s2025"], "plain single": p0, "plain pair": p0 + w * (align(p1, p0) - p0),
            "fast single": f0, "fast pair": f0 + w * (align_cf(f1, f0) - f0),
            "fast pair lstsq": f0 + w * (align(f1, f0) - f0)}
    it = eg.G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    parts = rgb.split("/")
    rows = []
    for name, p in cand.items():
        m = screen.score(p, gt, mask)
        rows.append({"dataset": d, "domain": d if d == "nyuv2" else f"diode_{'indoor' if 'indoors' in rgb else 'outdoor'}",
                     "group": "/".join(parts[:3]) if d == "diode" else parts[1], "index": i, "method": name,
                     "absrel": m["absrel"], "delta1": m["delta1"], "ls": eg.ls_fit(p, gt, mask, d)[0],
                     "first_mad": float(np.abs(f0 - p0).mean()), "second_mad": float(np.abs(f1 - p1).mean())})
    return rows


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--nyu-run")
    pa.add_argument("--diode-run")
    pa.add_argument("--workers", type=int, default=32)
    pa.add_argument("--limit", type=int, default=None)
    a = pa.parse_args()
    from multiprocessing import Pool
    from methods.common import new_run, write_json

    FAST.update({d: r.rstrip("/") for d, r in (("nyuv2", a.nyu_run), ("diode", a.diode_run)) if r})
    for d, pat in (("nyuv2", "explore9_nyuv2_test_*"), ("diode", "explore9_diode_rest_*")):
        eg.RUNS[d] += [r for r in run_with(pat, CFG[d][1]) if r not in eg.RUNS[d]]
    jobs = {}
    for d in FAST:
        rgb = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{eg.RUNS[d][0]}/metrics.csv"))}
        fast = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{FAST[d]}/images.csv"))}
        if any(rgb[i] != fast[i] for i in fast):
            raise RuntimeError(f"{d}: image list of the fast run does not match the saved predictions")
        idx = sorted(fast)
        if a.limit:
            idx = idx[:: max(1, len(idx) // a.limit)][: a.limit]
        jobs[d] = [(i, rgb[i]) for i in idx]
    run_dir = new_run("fast_full_score", {
        "script": "methods/analysis/fast_full_score.py", "plain_runs": eg.RUNS, "fast_runs": FAST, "configs": CFG,
        "n": {d: len(j) for d, j in jobs.items()}, "alignment": "official ppd_ransac_log, random_state 42",
        "diagnostic": "least squares in log space, same pixels", "inference": "none (saved predictions)",
        "bootstrap": "paired, groups (scan / scene), 5000, seed 2025"})
    print(f"RUN_DIR={run_dir}", flush=True)
    rows = []
    for d in FAST:
        with Pool(a.workers, eg.init, (d,)) as pool:
            for n, out in enumerate(pool.imap(work, jobs[d], chunksize=2)):
                rows += out
                if (n + 1) % 100 == 0:
                    print(f"{d} [{n + 1}/{len(jobs[d])}]", flush=True)
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows, run_dir / "summary.csv")
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
