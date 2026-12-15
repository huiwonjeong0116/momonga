"""Why does flip TTA help indoors but not outdoors (DIODE)? Offline, saved predictions only.

Per image (S = native view, F = flipped view flipped back), indoor vs outdoor:
  AbsRel of S, F and fusions of the two:
    fuse_ls      F least-squares aligned to S over all pixels (the method as evaluated)
    fuse_valid   alignment only over GT-valid pixels (uses the GT mask: diagnostic)
    fuse_robust  alignment only over pixels inside S's 5-95% value range (no GT)
    fuse_oracle  each view RANSAC-aligned to GT first, log-depths averaged (upper bound
                 of averaging; separates "views disagree" from "cross-view alignment fails")
  disagreement |S - aligned F| inside / outside the GT-valid mask, fraction of S pixels near
  the output range ends (|S| > 0.98), fraction of invalid (sky / out-of-range) pixels.
Usage: python -m methods.inference.outdoor.outdoor_analysis RUN --indices FILE [--a res1024 --b res1024_flip]
"""

from __future__ import annotations

import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--indices", required=True)
    p.add_argument("--a", default="res1024")
    p.add_argument("--b", default="res1024_flip")
    a = p.parse_args()

    from pathlib import Path
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align, load
    from methods.evaluation import evaluate_ppd

    screen.DATASET = "diode"
    data = load([a.run])
    rgb = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(Path(a.run) / "metrics.csv"))}
    wanted = {int(x) for x in Path(a.indices).read_text().split()}
    idx = sorted(i for i in data if i in wanted and a.a in data[i] and a.b in data[i])
    ds = screen.gt_dataset("test")

    def ls_on(p, ref, m):
        A = np.stack([p[m], np.ones(m.sum())], 1).astype(np.float64)
        (s, t), *_ = np.linalg.lstsq(A, ref[m].astype(np.float64), rcond=None)
        return (s * p + t).astype(np.float32)

    out = []
    for i in idx:
        item = ds[i]
        gt = item["depth_raw_linear"].squeeze().numpy()
        mask = item["valid_mask_raw"].squeeze().numpy().astype(bool)
        S, F = data[i][a.a].astype(np.float32), data[i][a.b].astype(np.float32)
        lo, hi = np.percentile(S, [5, 95])
        robust = (S >= lo) & (S <= hi)
        fused = {"S": S, "F": F,
                 "fuse_ls": (S + align(F, S)) / 2,
                 "fuse_valid": (S + ls_on(F, S, mask)) / 2,
                 "fuse_robust": (S + ls_on(F, S, robust)) / 2}
        rS, rF = evaluate_ppd(S, gt, mask, "diode"), evaluate_ppd(F, gt, mask, "diode")
        oracle = (np.log(np.clip(rS.aligned_depth, 1e-6, None)) + np.log(np.clip(rF.aligned_depth, 1e-6, None))) / 2
        fused["fuse_oracle"] = oracle.astype(np.float32)
        rec = {"index": i, "scene": "indoor" if "indoor" in rgb[i] else "outdoor"}
        for k, v in fused.items():
            rec[k] = screen.score(v, gt, mask)["absrel"]
        Fa = align(F, S)
        d = np.abs(S - Fa)
        rec["disagree_valid"] = float(d[mask].mean())
        rec["disagree_invalid"] = float(d[~mask].mean()) if (~mask).any() else float("nan")
        rec["invalid_frac"] = float((~mask).mean())
        rec["saturated_frac"] = float((np.abs(S) > 0.98).mean())
        rec["gt_log_range"] = float(np.ptp(np.log(gt[mask & (gt > 0)]))) if (mask & (gt > 0)).any() else float("nan")
        out.append(rec)
    with open(Path(a.run) / "outdoor_analysis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    rng = np.random.default_rng(0)
    for scene in ("indoor", "outdoor"):
        R = [r for r in out if r["scene"] == scene]
        base = np.array([r["S"] for r in R])
        boot = rng.integers(0, len(R), (5000, len(R)))
        print(f"\n{scene}: n={len(R)}  mean AbsRel S={base.mean():.5f}")
        for k in ("F", "fuse_ls", "fuse_valid", "fuse_robust", "fuse_oracle"):
            v = np.array([r[k] for r in R])
            b = (v[boot].mean(1) / base[boot].mean(1) - 1) * 100
            rel = v / base - 1
            print(f"  {k:12s} mean {(v.mean() / base.mean() - 1) * 100:+6.2f}% [{np.percentile(b, 2.5):+6.2f},"
                  f"{np.percentile(b, 97.5):+6.2f}]  median per-image {np.median(rel) * 100:+6.2f}%  "
                  f"improved {np.mean(v < base) * 100:4.1f}%")
        for k in ("disagree_valid", "disagree_invalid", "invalid_frac", "saturated_frac", "gt_log_range"):
            print(f"  {k:16s} median {np.nanmedian([r[k] for r in R]):.4f}")
        # how concentrated is the mean change of fuse_ls?
        delta = np.array([r["fuse_ls"] - r["S"] for r in R])
        order = np.argsort(-np.abs(delta))
        print(f"  sum of AbsRel change fuse_ls: {delta.sum():+.4f}; top-5 images carry {delta[order[:5]].sum():+.4f}"
              f"; top-5: {[(R[j]['index'], round(float(delta[j]), 4), round(R[j]['S'], 3)) for j in order[:5]]}")


if __name__ == "__main__":
    main()
