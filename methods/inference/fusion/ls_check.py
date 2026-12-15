"""Supplementary check (offline, no GPU): mean ensembles of saved conditions scored with the official PPD alignment
(log-space RANSAC) AND with plain least-squares alignment in log space on the same pixels.

Why: on DIODE outdoor the official RANSAC alignment fails on a few images (narrow or wide inlier threshold after the
DIODE gradient filter; see logs/mskim/diode330_analysis.png), which can hide or fake differences between methods.
LS alignment: same resizing / depth-range mask / DIODE gradient filter / positive-GT mask as the official code;
log GT = s * pred + b fitted by least squares; depth = exp(.), clipped like the official code; AbsRel and delta1.
The official protocol is NOT changed; this is a robustness check only.

Each set is 'label=a+b+c'; members are least-squares aligned to the first and averaged (as everywhere in this
project). Change vs --ref (paired bootstrap 95% CI) for all / indoor / outdoor, under both alignments.

Usage: python -m methods.inference.fusion.ls_check RUN [RUN ...] --split test --indices FILE --sets "..." --ref base
"""

from __future__ import annotations

from methods.common import ROOT as PROJECT_ROOT
import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")
BASE = str(PROJECT_ROOT)


def ls_score(pred, gt, mask):
    import numpy as np
    from evaluation.depth import eval as official
    from evaluation.src.util.alignment import depth2log_space

    gt, mask, pred = official._resize_for_ppd_protocol(gt, mask, pred, "diode")
    mask = official._apply_ppd_mask(gt, mask, "diode")
    mask = official._apply_diode_gradient_filter(gt, mask, "diode")
    gl, pos = depth2log_space(gt, return_mask=True)
    m = mask & pos
    x, y = pred[m].astype(np.float64), gl[m].astype(np.float64)
    A = np.stack([x, np.ones_like(x)], 1)
    (s, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    d = np.exp(s * pred + b)
    d = np.clip(official._clip_depth_like_ppd(d, gt, m), 1e-6, None)
    r = d[m] / gt[m]
    return float(np.mean(np.abs(d[m] - gt[m]) / gt[m])), float(np.mean(np.maximum(r, 1 / r) < 1.25))


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("runs", nargs="+")
    pa.add_argument("--split", default="test")
    pa.add_argument("--indices", required=True)
    pa.add_argument("--sets", required=True)
    pa.add_argument("--ref", required=True)
    a = pa.parse_args()
    from pathlib import Path
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align

    os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{BASE}/cache/mskim/data"
    screen.DATASET = "diode"
    sets = []
    for s in a.sets.split(";"):
        label, _, body = s.partition("=")
        sets.append((label.strip(), [m.strip() for m in body.split("+")]))
    need = {m for _, ms in sets for m in ms}
    keep = {int(x) for x in Path(a.indices).read_text().split()}
    preds, rgb = {}, {}
    for r_ in a.runs:
        for r in csv.DictReader(open(f"{r_}/metrics.csv")):
            rgb[int(r["index"])] = r["rgb"]
        for f in sorted(Path(r_, "predictions").glob("*.npz")):
            i = int(f.stem)
            if i in keep:
                z = np.load(f)
                preds.setdefault(i, {}).update({k: z[k] for k in z.files if k in need})
    idx = sorted(i for i in preds if need <= set(preds[i]))
    if not idx:
        raise SystemExit(f"no image has all of {sorted(need)}")
    ds = screen.gt_dataset(a.split)
    res = {label: [] for label, _ in sets}
    for n, i in enumerate(idx):
        it = ds[i]
        gt = it["depth_raw_linear"].squeeze().numpy()
        mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
        for label, ms in sets:
            first = preds[i][ms[0]].astype(np.float32)
            p = np.mean([first] + [align(preds[i][m].astype(np.float32), first) for m in ms[1:]], 0)
            s = screen.score(p, gt, mask)
            res[label].append((s["absrel"], s["delta1"], *ls_score(p, gt, mask)))
        if (n + 1) % 50 == 0:
            print(f"[{n + 1}/{len(idx)}]", flush=True)
    R = {k: np.array(v) for k, v in res.items()}
    out = np.array(["outdoor" in rgb[i] for i in idx])
    rng = np.random.default_rng(0)
    for ref in a.ref.split(","):
      for g, sel in [("all", np.ones(len(idx), bool)), ("indoor", ~out), ("outdoor", out)]:
        boot = rng.integers(0, sel.sum(), (5000, sel.sum()))
        print(f"\nDIODE {a.split} {g} n={sel.sum()}  (vs {ref}; official = RANSAC, LS = least squares)")
        for label, ms in sets:
            cells = []
            for col, name in ((0, "official"), (2, "LS")):
                x = R[label][sel][:, col]
                r = R[ref][sel][:, col]
                bb = (x[boot].mean(1) / r[boot].mean(1) - 1) * 100
                lo, hi = np.percentile(bb, [2.5, 97.5])
                tag = "better" if hi < 0 else "worse" if lo > 0 else ""
                cells.append(f"{name:8s} {x.mean() * 100:5.2f} {(x.mean() / r.mean() - 1) * 100:+6.2f}% [{lo:+6.2f}, {hi:+6.2f}] {tag:6s}")
            print(f"  {label:12s} passes {len(ms)}  " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
