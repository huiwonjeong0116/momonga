"""Offline analysis for folder 22 (CPU, no inference): how to merge a full-size Stage-2 pass with a smaller
Stage-1 flipped pass.

  merged = first + w * lowpass_sigma(align(second, first) - first)

lowpass = Gaussian blur with sigma px at the prediction resolution (sigma 0: none); w = 0.5, sigma = 0 is the
uniform mean of folder 15. Grid: w in {0.3, 0.4, 0.5} x sigma in {0, 8, 24}. Least-squares alignment to GT on the
official evaluation pixels; change vs the first member alone; paired bootstrap over groups (DIODE scan, NYU
scene), 5000 resamples, seed 2025. "cv": the cell is chosen per dataset on 4/5 of the groups (lowest mean AbsRel)
and applied to the held-out fifth (5 folds, group split seed 2025).

Reads the same folder-15 runs as asym_pairs.py.

Usage: python -m methods.analysis.selection.asym_fusion [--workers 16] [--limit N] [--weights 0.3,0.4,0.5] [--sigmas 0,8,24]
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.selection.asym_pairs  # noqa: E402,F401  (sets variant_diversity.SOURCES to the folder-15 runs)
from methods.analysis.ensemble.ensemble_gain import G, ls_fit  # noqa: E402
from methods.analysis.ensemble.variant_diversity import SOURCES, init  # noqa: E402

CELLS = [(w, s) for s in (0, 8, 24) for w in (0.3, 0.4, 0.5)]  # replaced in main() by --weights / --sigmas
FIELDS = ["dataset", "domain", "group", "index", "rgb", "variant", "w", "sigma", "ls_base", "ls"]


def work(job):
    import numpy as np
    from scipy.ndimage import gaussian_filter
    from methods.inference.ensemble import align

    run, i, variants = job
    d = G["dataset"]
    z = np.load(f"{run}/predictions/{i:04d}.npz")
    it = G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    b = z[SOURCES[d][0]].astype(np.float32)
    ls_b = ls_fit(b, gt, mask, d)[0]
    rows = []
    for v in variants:
        diff = align(z[v].astype(np.float32), b) - b
        low = {s: gaussian_filter(diff, s, mode="nearest") if s else diff for s in {c[1] for c in CELLS}}
        rows += [{"dataset": d, "index": i, "variant": v, "w": w, "sigma": s, "ls_base": ls_b,
                  "ls": ls_fit(b + w * low[s], gt, mask, d)[0]} for w, s in CELLS]
    return rows


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=16)
    pa.add_argument("--limit", type=int, default=None)
    pa.add_argument("--weights", default="0.3,0.4,0.5")
    pa.add_argument("--sigmas", default="0,8,24")
    a = pa.parse_args()
    from multiprocessing import Pool
    import numpy as np
    from methods.common import new_run, write_json

    CELLS[:] = [(float(w), int(s)) for s in a.sigmas.split(",") for w in a.weights.split(",")]  # before the pools fork
    if (0.5, 0) not in CELLS:
        raise SystemExit("the grid must hold the uniform mean (w 0.5, sigma 0)")
    run_dir = new_run("asym_fusion", {
        "script": "methods/analysis/selection/asym_fusion.py", "source_runs": {d: s[2] for d, s in SOURCES.items()},
        "first": {d: s[0] for d, s in SOURCES.items()}, "cells_w_sigma": CELLS, "inference": "none (saved predictions)",
        "alignment": "least squares in log space on the official evaluation pixels",
        "cv": "5 folds over groups, split seed 2025, cell chosen per dataset by mean AbsRel on the training folds",
        "bootstrap": "paired, groups (scan / scene), 5000, seed 2025"})
    print(f"RUN_DIR={run_dir}", flush=True)
    rows = []
    for d, (base, split, runs) in SOURCES.items():
        run = runs[0]
        meta = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{run}/metrics.csv"))}
        files = sorted(glob.glob(f"{run}/predictions/*.npz"))[: a.limit]
        variants = [k for k in np.load(files[0]).files if k != base]
        with Pool(a.workers, init, (d, split)) as pool:
            for out in pool.imap(work, [(run, int(os.path.basename(f)[:-4]), variants) for f in files], chunksize=2):
                for r in out:
                    rgb = meta[r["index"]]
                    parts = rgb.split("/")
                    r.update(rgb=rgb, domain=d if d == "nyuv2" else f"diode_{'indoor' if 'indoors' in rgb else 'outdoor'}",
                             group="/".join(parts[:3]) if d == "diode" else parts[1])
                rows += out
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)

    table = []
    for d in SOURCES:
        dr = [r for r in rows if r["dataset"] == d]
        imgs = sorted({r["index"] for r in dr})
        info = {r["index"]: (r["domain"], r["group"]) for r in dr}
        base = np.array([next(r["ls_base"] for r in dr if r["index"] == i) for i in imgs])
        groups = sorted({g for _, g in info.values()})
        fold_of = dict(zip(groups, np.random.default_rng(2025).permutation(len(groups)) % 5))
        fold = np.array([fold_of[info[i][1]] for i in imgs])
        for v in dict.fromkeys(r["variant"] for r in dr):
            val = {c: np.array([x for _, x in sorted((r["index"], r["ls"]) for r in dr if r["variant"] == v and (r["w"], r["sigma"]) == c)])
                   for c in CELLS}
            cv, picks = np.empty(len(imgs)), []
            for k in range(5):
                best = min(CELLS, key=lambda c: val[c][fold != k].mean())
                picks.append(best)
                cv[fold == k] = val[best][fold == k]
            val["cv"] = cv
            for dom in sorted({x for x, _ in info.values()}):
                sel = np.array([info[i][0] == dom for i in imgs])
                gs = sorted({info[i][1] for i in np.array(imgs)[sel]})
                members = [np.array([n for n, i in enumerate(np.array(imgs)[sel]) if info[i][1] == g]) for g in gs]
                rng = np.random.default_rng(2025)
                boot = [np.concatenate([members[g] for g in rng.integers(0, len(gs), len(gs))]) for _ in range(5000)]
                b0, u = base[sel], val[(0.5, 0)][sel]
                print(f"\n{dom} {v} n={sel.sum()} (cv picks {picks}): cell | LS vs first | difference to uniform mean in pp [group CI]")
                for c, x in val.items():
                    x = x[sel]
                    dd = [(x[j].mean() - u[j].mean()) / b0[j].mean() * 100 for j in boot]
                    lo, hi = np.percentile(dd, [2.5, 97.5])
                    row = {"domain": dom, "variant": v, "cell": "cv" if c == "cv" else f"w{c[0]}_s{c[1]}", "n": int(sel.sum()),
                           "ls": (x.mean() / b0.mean() - 1) * 100, "vs_uniform": (x.mean() - u.mean()) / b0.mean() * 100,
                           "vs_uniform_lo": lo, "vs_uniform_hi": hi}
                    table.append(row)
                    print(f"  {row['cell']:9s} {row['ls']:+6.2f}% | {row['vs_uniform']:+5.2f} [{lo:+5.2f},{hi:+5.2f}]", flush=True)
    with open(run_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
