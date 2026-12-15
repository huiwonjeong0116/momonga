"""Offline (CPU, no inference): a fixed, image-independent correction of the compressed ends of the depth range.

Fit (selection images only: NYUv2 train 100, DIODE dev 100): per image, least-squares alignment of the prediction to
GT in log space; signed error divided by the aligned 5-95 percentile range of the prediction, averaged inside 20
bins of the within-image rank of the predicted value; curve g = mean over images (equal weight).
Apply (no GT): p' = p - (p95 - p5) * g(rank of p).
Test (evaluation images: NYUv2 test 654, DIODE rest 671): AbsRel before / after, least-squares and official
alignment, paired bootstrap over groups (scan / scene), 5000 resamples, seed 2025.
Kinds: single = one Stage-2 pass; s1flip = mean of Stage 2 and Stage 1 on the flipped input (folder 09). Each kind
uses the curve fitted on the same kind. Curves: unified (all 200 selection images), and per dataset for reference.

Usage: python -m methods.analysis.diagnostics.range_correction [--workers 24] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.ensemble.ensemble_gain as eg  # noqa: E402

RM = f"{eg.BASE}/results/runs/mskim"
FIT = {"nyuv2": ("train", [sorted(glob.glob(f"{RM}/explore9_nyuv2_train_*"))[0]], ("res768", "res768_c.s1.f")),
       "diode": ("test", [sorted(glob.glob(f"{RM}/explore9_diode_dev_*"))[0]], ("res1024", "res1024_c.s1.f"))}
TEST = {"nyuv2": ("res768", "res768_wf0"), "diode": ("res1024", "res1024_wf0")}
BINS = 20
CURVES = {}
FIELDS = ["dataset", "domain", "group", "index", "rgb", "kind", "curve", "ls_before", "off_before", "ls", "off"]


def kinds(preds, a, b):
    from methods.inference.ensemble import align

    return {"single": preds[a], "s1flip": (preds[a] + align(preds[b], preds[a])) / 2}


def rank_bins(p):
    import numpy as np

    q = np.empty(p.size)
    q[np.argsort(p, axis=None)] = (np.arange(p.size) + 0.5) / p.size
    return q.reshape(p.shape)


def correct(p, g):
    import numpy as np

    lo, hi = np.percentile(p, [5, 95])
    return (p - (hi - lo) * np.interp(rank_bins(p), (np.arange(BINS) + 0.5) / BINS, g)).astype(np.float32)


def fit_work(job):
    import numpy as np
    from evaluation.depth import eval as official
    from evaluation.src.util.alignment import depth2log_space

    d, run, i = job
    z = np.load(f"{run}/predictions/{i:04d}.npz")
    it = eg.G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    out = {}
    for kind, p in kinds({k: z[k].astype(np.float32) for k in FIT[d][2]}, *FIT[d][2]).items():
        g, m, pr = official._resize_for_ppd_protocol(gt, mask, p, d)
        m = official._apply_diode_gradient_filter(g, official._apply_ppd_mask(g, m, d), d)
        gl, pos = depth2log_space(g, return_mask=True)
        m &= pos
        x, y = pr[m].astype(np.float64), gl[m].astype(np.float64)
        (s, b), *_ = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1), y, rcond=None)
        lo, hi = np.percentile(pr, [5, 95])
        e = (s * x + b - y) / (s * (hi - lo))  # error in units of the prediction's own 5-95 range
        idx = np.minimum((rank_bins(pr)[m] * BINS).astype(int), BINS - 1)
        n = np.bincount(idx, minlength=BINS)
        out[kind] = np.where(n > 0, np.bincount(idx, e, BINS) / np.maximum(n, 1), np.nan)
    return d, out


def init_fit(d):
    from methods.analysis.ensemble.variant_diversity import init

    init(d, FIT[d][0])


def test_work(job):
    import numpy as np

    i, rgb = job
    d, screen = eg.G["dataset"], eg.G["screen"]
    preds = {}
    for run in eg.RUNS[d]:
        f = f"{run}/predictions/{i:04d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            preds.update({k: z[k].astype(np.float32) for k in TEST[d] if k in z.files and k not in preds})
    it = eg.G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    parts = rgb.split("/")
    rows = []
    for kind, p in kinds(preds, *TEST[d]).items():
        ls0, off0 = eg.ls_fit(p, gt, mask, d)[0], screen.score(p, gt, mask)["absrel"]
        for curve in ("unified", "own_dataset"):
            c = correct(p, CURVES[kind]["unified" if curve == "unified" else d])
            rows.append({"dataset": d, "index": i, "rgb": rgb, "kind": kind, "curve": curve, "ls_before": ls0,
                         "off_before": off0, "ls": eg.ls_fit(c, gt, mask, d)[0], "off": screen.score(c, gt, mask)["absrel"],
                         "domain": d if d == "nyuv2" else f"diode_{'indoor' if 'indoors' in rgb else 'outdoor'}",
                         "group": "/".join(parts[:3]) if d == "diode" else parts[1]})
    return rows


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=24)
    pa.add_argument("--limit", type=int, default=None)
    a = pa.parse_args()
    import json
    from multiprocessing import Pool
    from pathlib import Path
    import numpy as np
    from methods.common import new_run, write_json

    per = {"single": {}, "s1flip": {}}
    for d, (_, runs, _) in FIT.items():
        idx = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f"{runs[0]}/predictions/*.npz"))
        with Pool(a.workers, init_fit, (d,)) as pool:
            for dd, out in pool.imap(fit_work, [(d, runs[0], i) for i in idx], chunksize=2):
                for kind, v in out.items():
                    per[kind].setdefault(dd, []).append(v)
    for kind, by in per.items():
        CURVES[kind] = {d: np.nanmean(v, 0) for d, v in by.items()}
        CURVES[kind]["unified"] = np.nanmean(np.concatenate([np.array(v) for v in by.values()]), 0)
        for name, g in CURVES[kind].items():
            print(f"curve {kind:6s} {name:8s} (near -> far, x1000): " + " ".join(f"{x * 1000:+.0f}" for x in g), flush=True)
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
    run_dir = new_run("range_correction", {
        "script": "methods/analysis/diagnostics/range_correction.py", "fit_runs": {d: v[1] for d, v in FIT.items()},
        "fit_members": {d: v[2] for d, v in FIT.items()}, "test_runs": eg.RUNS, "test_members": TEST, "bins": BINS,
        "indices": {d: [i for i, _ in j] for d, j in jobs.items()}, "inference": "none (saved predictions)",
        "official_alignment": "ppd_ransac_log", "supplementary_alignment": "least squares in log space, same pixels",
        "bootstrap": "paired, groups (scan / scene), 5000, seed 2025"})
    print(f"RUN_DIR={run_dir}", flush=True)
    (run_dir / "curves.json").write_text(json.dumps({k: {n: g.tolist() for n, g in v.items()} for k, v in CURVES.items()}, indent=1))
    rows = []
    for d in eg.RUNS:
        with Pool(a.workers, eg.init, (d,)) as pool:  # forked after CURVES is filled
            for out in pool.imap(test_work, jobs[d], chunksize=4):
                rows += out
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    rng = np.random.default_rng(2025)
    table = []
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        x0 = [r for r in rows if r["domain"] == dom and r["kind"] == "single" and r["curve"] == "unified"]
        groups = sorted({r["group"] for r in x0})
        members = [np.array([n for n, r in enumerate(x0) if r["group"] == g]) for g in groups]
        boot = [np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
        print(f"\n{dom}: n={len(x0)} | kind curve | LS change of the correction [group CI] (groups better) | official change [group CI]")
        for kind in ("single", "s1flip"):
            for curve in ("unified", "own_dataset"):
                v = {k: np.array([float(r[k]) for r in rows if r["domain"] == dom and r["kind"] == kind and r["curve"] == curve])
                     for k in FIELDS[7:]}
                row = {"domain": dom, "kind": kind, "curve": curve, "n": len(x0), "groups": len(groups)}
                for k in ("ls", "off"):
                    row[k] = (v[k].mean() / v[f"{k}_before"].mean() - 1) * 100
                    row[f"{k}_lo"], row[f"{k}_hi"] = np.percentile(
                        [(v[k][j].mean() / v[f"{k}_before"][j].mean() - 1) * 100 for j in boot], [2.5, 97.5])
                row["ls_groups_better"] = sum(v["ls"][m].mean() < v["ls_before"][m].mean() for m in members)
                table.append(row)
                print(f"  {kind:6s} {curve:11s} | {row['ls']:+6.2f}% [{row['ls_lo']:+6.2f},{row['ls_hi']:+6.2f}] "
                      f"({row['ls_groups_better']}/{len(groups)}) | {row['off']:+6.2f}% [{row['off_lo']:+6.2f},{row['off_hi']:+6.2f}]", flush=True)
    with open(run_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
