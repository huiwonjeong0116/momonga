"""Offline (CPU, no inference): how much of the error sits on pixels where the Stage-2 output is saturated?

Training targets are normalised with per-image 2-98 percentiles to [-1, 1] and clipped, and the VAE decoder clamps
its output to [-1, 1]; saved predictions therefore have 1-2% of the pixels at each limit. Saturated = Stage-2
prediction <= -0.995 (near side) or >= 0.995 (far side). For the single pass and for the s1flip pair (folder 09):
share of evaluated pixels, share of the relative error |exp(e) - 1| after least-squares alignment, signed mean log
error on each side, and the AbsRel of the remaining pixels with the alignment fitted with / without the saturated ones.

Usage: python -m methods.analysis.diagnostics.saturation [--workers 24] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.ensemble.ensemble_gain as eg  # noqa: E402

MEMBERS = {"nyuv2": ("res768", "res768_wf0"), "diode": ("res1024", "res1024_wf0")}
FIELDS = ["dataset", "domain", "index", "rgb", "kind", "pix_lo", "pix_hi", "rel_all", "rel_lo", "rel_hi",
          "signed_lo", "signed_hi", "rest_std_fit", "rest_refit"]


def work(job):
    import numpy as np
    from evaluation.depth import eval as official
    from evaluation.src.util.alignment import depth2log_space
    from methods.inference.ensemble import align

    i, rgb = job
    d = eg.G["dataset"]
    preds = {}
    for run in eg.RUNS[d]:
        f = f"{run}/predictions/{i:04d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            preds.update({k: z[k].astype(np.float32) for k in MEMBERS[d] if k in z.files and k not in preds})
    it = eg.G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    a, b = (preds[k] for k in MEMBERS[d])
    rows = []
    for kind, p in (("single", a), ("s1flip", (a + align(b, a)) / 2)):
        g, m, pr = official._resize_for_ppd_protocol(gt, mask, p, d)
        _, _, ar = official._resize_for_ppd_protocol(gt, mask, a, d)
        m = official._apply_diode_gradient_filter(g, official._apply_ppd_mask(g, m, d), d)
        gl, pos = depth2log_space(g, return_mask=True)
        m &= pos
        x, y, s2 = pr[m].astype(np.float64), gl[m].astype(np.float64), ar[m]
        fit = lambda k: np.linalg.lstsq(np.stack([x[k], np.ones(k.sum())], 1), y[k], rcond=None)[0]  # noqa: E731
        lo, hi = s2 <= -0.995, s2 >= 0.995
        rest = ~(lo | hi)
        (s, c), (s_r, c_r) = fit(np.ones_like(lo)), fit(rest)
        e = s * x + c - y
        rel = np.abs(np.exp(e) - 1)
        rows.append({"dataset": d, "index": i, "rgb": rgb, "kind": kind, "pix_lo": lo.mean(), "pix_hi": hi.mean(),
                     "domain": d if d == "nyuv2" else f"diode_{'indoor' if 'indoors' in rgb else 'outdoor'}",
                     "rel_all": rel.mean(), "rel_lo": rel[lo].sum() / len(rel), "rel_hi": rel[hi].sum() / len(rel),
                     "signed_lo": e[lo].mean() if lo.any() else "", "signed_hi": e[hi].mean() if hi.any() else "",
                     "rest_std_fit": rel[rest].mean(),
                     "rest_refit": np.abs(np.exp(s_r * x[rest] + c_r - y[rest]) - 1).mean()})
    return rows


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=24)
    pa.add_argument("--limit", type=int, default=None)
    a = pa.parse_args()
    from multiprocessing import Pool
    from pathlib import Path
    import numpy as np
    from methods.common import new_run, write_json

    jobs = {}
    for d in eg.RUNS:
        rgb = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{eg.RUNS[d][0]}/metrics.csv"))}
        idx = sorted(rgb)
        if d == "diode":
            keep = {int(x) for x in Path(f"{eg.BASE}/data/test/diode_rest671.txt").read_text().split()}
            idx = [i for i in idx if i in keep]
        jobs[d] = [(i, rgb[i]) for i in (idx[:: max(1, len(idx) // a.limit)][: a.limit] if a.limit else idx)]
    run_dir = new_run("saturation", {
        "script": "methods/analysis/diagnostics/saturation.py", "source_runs": eg.RUNS, "members": MEMBERS, "threshold": 0.995,
        "indices": {d: [i for i, _ in j] for d, j in jobs.items()}, "inference": "none (saved predictions)",
        "alignment": "least squares in log space on the official evaluation pixels"})
    print(f"RUN_DIR={run_dir}", flush=True)
    rows = []
    for d in eg.RUNS:
        with Pool(a.workers, eg.init, (d,)) as pool:
            for out in pool.imap(work, jobs[d], chunksize=4):
                rows += out
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    lines = []
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        for kind in ("single", "s1flip"):
            x = [r for r in rows if r["domain"] == dom and r["kind"] == kind]
            v = {k: np.array([float(r[k]) for r in x if r[k] != ""]) for k in FIELDS[5:]}
            lines.append(
                f"{dom:13s} {kind:6s} n={len(x)} | saturated pixels near {v['pix_lo'].mean() * 100:.2f}% far {v['pix_hi'].mean() * 100:.2f}% | "
                f"error share near {v['rel_lo'].sum() / v['rel_all'].sum() * 100:.1f}% far {v['rel_hi'].sum() / v['rel_all'].sum() * 100:.1f}% "
                f"(total {(v['rel_lo'].sum() + v['rel_hi'].sum()) / v['rel_all'].sum() * 100:.1f}% on "
                f"{(v['pix_lo'].mean() + v['pix_hi'].mean()) * 100:.2f}% of pixels) | signed log error near {v['signed_lo'].mean():+.4f} "
                f"far {v['signed_hi'].mean():+.4f} | rest of pixels: AbsRel {v['rest_std_fit'].mean():.5f}, refit without saturated "
                f"{v['rest_refit'].mean():.5f} ({(v['rest_refit'].mean() / v['rest_std_fit'].mean() - 1) * 100:+.2f}%)")
    text = "\n".join(lines)
    print(text, flush=True)
    (run_dir / "summary.txt").write_text(text + "\n")
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
