"""Where does the DIODE outdoor error come from? Diagnostics from saved predictions (offline, uses GT; not a method).

1. Per-image oracle: AbsRel of each available member and of the best member per image (chosen with GT), to bound
   what any per-image selection or scene switch could gain.
2. Error decomposition of the official-weights prediction (resL): share of the image-mean AbsRel carried by
   GT depth bins and by pixels where the raw prediction is saturated at the far end (> 0.98).
3. Concentration: share of the subset's total AbsRel carried by the worst 5% / 10% of images.

Usage: python -m methods.inference.outdoor.outdoor_oracle --runs RUN [RUN ...] --indices FILE [--group outdoor]
"""

from __future__ import annotations

from methods.common import ROOT as PROJECT_ROOT
import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")
BASE = str(PROJECT_ROOT)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--runs", nargs="+", required=True)
    pa.add_argument("--indices", required=True)
    pa.add_argument("--group", default="outdoor")
    pa.add_argument("--b", default="res1024")
    a = pa.parse_args()
    from pathlib import Path
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align
    from methods.evaluation import evaluate_ppd

    os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{BASE}/cache/mskim/data"
    screen.DATASET = "diode"
    keep = {int(x) for x in Path(a.indices).read_text().split()}
    preds, rgb = {}, {}
    for r_ in a.runs:
        for r in csv.DictReader(open(f"{r_}/metrics.csv")):
            rgb[int(r["index"])] = r["rgb"]
        for f in sorted(Path(r_, "predictions").glob("*.npz")):
            i = int(f.stem)
            if i in keep:
                z = np.load(f)
                preds.setdefault(i, {}).update({k: z[k] for k in z.files})
    idx = sorted(i for i in preds if a.group in rgb[i] and a.b in preds[i])
    common = set.intersection(*[set(preds[i]) for i in idx])
    members = sorted(common)
    b = a.b
    fused = {}
    if {b, f"{b}_flip"} <= common:
        fused["flip TTA"] = [b, f"{b}_flip"]
    if {b, f"{b}_flip", f"{b}_wi0", f"{b}_wf0"} <= common:
        fused["Stage 2 + Stage 1, each + flip"] = [b, f"{b}_flip", f"{b}_wi0", f"{b}_wf0"]
    ds = screen.gt_dataset("test")
    bins = [0, 5, 10, 20, 40, 80, 1e9]
    rows = []
    share_bin = np.zeros(len(bins) - 1)
    frac_bin = np.zeros(len(bins) - 1)
    share_sat, frac_sat = 0.0, 0.0
    for i in idx:
        it = ds[i]
        gt = it["depth_raw_linear"].squeeze().numpy()
        mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
        p = {k: preds[i][k].astype(np.float32) for k in members}
        for name, ms in fused.items():
            first = p[ms[0]]
            p[name] = np.mean([first] + [align(p[m], first) for m in ms[1:]], 0)
        row = {k: screen.score(v, gt, mask)["absrel"] for k, v in p.items()}
        rows.append(row)
        r = evaluate_ppd(p[b], gt, mask, "diode")
        m = r.mask
        err = np.abs(r.aligned_depth[m] - r.gt[m]) / r.gt[m]
        g = r.gt[m]
        tot = err.sum()
        for k in range(len(bins) - 1):
            sel = (g >= bins[k]) & (g < bins[k + 1])
            share_bin[k] += err[sel].sum() / tot / len(idx)
            frac_bin[k] += sel.mean() / len(idx)
        pr = p[b].reshape(r.mask.shape) if p[b].shape == r.mask.shape else None
        if pr is not None:
            sat = pr[m] > 0.98
            share_sat += err[sat].sum() / tot / len(idx)
            frac_sat += sat.mean() / len(idx)
    names = list(rows[0])
    X = np.array([[row[k] for k in names] for row in rows])
    base = X[:, names.index(b)]
    print(f"DIODE {a.group}, n={len(idx)}; members: {names}")
    print("mean AbsRel x100 (change vs official-weights single pass):")
    for j, k in enumerate(names):
        print(f"  {k:34s} {X[:, j].mean() * 100:6.3f}  ({(X[:, j].mean() / base.mean() - 1) * 100:+6.2f}%)")
    singles = [j for j, k in enumerate(names) if k in members]
    print(f"  {'oracle: best single member per image':34s} {X[:, singles].min(1).mean() * 100:6.3f}  "
          f"({(X[:, singles].min(1).mean() / base.mean() - 1) * 100:+6.2f}%)")
    print(f"  {'oracle: best of everything per image':34s} {X.min(1).mean() * 100:6.3f}  "
          f"({(X.min(1).mean() / base.mean() - 1) * 100:+6.2f}%)")
    srt = np.sort(base)[::-1]
    for q in (0.05, 0.10):
        k = max(1, int(round(q * len(srt))))
        print(f"worst {int(q * 100)}% of images ({k}) carry {srt[:k].sum() / srt.sum() * 100:.1f}% of the summed AbsRel")
    print("error share by GT depth (share of image AbsRel / share of valid pixels):")
    for k in range(len(bins) - 1):
        hi = "inf" if bins[k + 1] > 1e8 else f"{bins[k + 1]:g}"
        print(f"  {bins[k]:g}-{hi} m: {share_bin[k] * 100:5.1f}% / {frac_bin[k] * 100:5.1f}%")
    print(f"pixels with raw prediction > 0.98 (far end): {share_sat * 100:.1f}% of the error / {frac_sat * 100:.1f}% of pixels")


if __name__ == "__main__":
    main()
