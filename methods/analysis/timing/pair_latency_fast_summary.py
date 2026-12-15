"""Summary of pair_latency_fast.py runs on a shared GPU: time ratios split by how busy the GPU was (no GPU needed).

Each (image, repeat) is one triplet official / single / pair measured back to back. Other jobs on the GPU slow the
conditions in bursts, and not all conditions by the same factor, so the ratio to the official default depends on the
load. Reported per run:
  median      pre-registered estimator: per-image median over repeats, ratio of the means, bootstrap over images
  triplet     median over triplets of the within-triplet ratio, for all triplets, for quiet triplets (all three
              times within 1.2x of that condition's minimum in the run) and for busy ones (official > 1.5x its minimum)
  image min   per-image minimum over repeats, ratio of the means, bootstrap over images
  spread      max / min seconds per condition (1.0 = undisturbed)
and the parity columns of parity.csv (official RANSAC and, where present, least-squares AbsRel of fast vs plain pair).

Usage: python -m methods.analysis.timing.pair_latency_fast_summary RUN_DIR [RUN_DIR ...]
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

CONDS = ("official", "single", "pair")
PAIRS = (("single", "official"), ("pair", "official"), ("pair", "single"))


def main():
    for d in map(Path, sys.argv[1:]):
        cfg = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
        st = json.loads((d / "status.json").read_text())
        rows = list(csv.DictReader((d / "latency.csv").open()))
        trip = {}
        for r in rows:
            trip.setdefault((r["index"], r["repeat"]), {})[r["condition"]] = float(r["seconds"])
        A = np.array([[t[c] for c in CONDS] for t in trip.values()])
        lo = A.min(0)
        sets = {"all": np.ones(len(A), bool), "quiet": (A <= 1.2 * lo).all(1), "busy": A[:, 0] > 1.5 * lo[0]}
        print(f"== {d.name}  merged={bool(st['merged_lora_layers'])}  triplets={len(A)}  {cfg.get('settings', '')}")
        print("   spread max/min: " + ", ".join(f"{c} {A[:, k].max() / lo[k]:.1f}" for k, c in enumerate(CONDS))
              + " | min seconds: " + ", ".join(f"{c} {lo[k]:.3f}" for k, c in enumerate(CONDS)))
        print("   median (pre-registered): " + " ; ".join(
            f"{a}/{b} {st[f'{a}/{b}']['ratio']:.3f} [{st[f'{a}/{b}']['ci95'][0]:.3f}, {st[f'{a}/{b}']['ci95'][1]:.3f}]"
            for a, b in PAIRS))
        for name, sel in sets.items():
            if sel.sum() < 5:
                print(f"   triplet {name:5s} n={int(sel.sum()):3d}  (too few)")
                continue
            B = A[sel]
            rng = np.random.default_rng(0)
            out = []
            for a, b in PAIRS:
                x = B[:, CONDS.index(a)] / B[:, CONDS.index(b)]
                bs = np.median(x[rng.integers(0, len(x), (5000, len(x)))], 1)
                out.append(f"{a}/{b} {np.median(x):.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
            print(f"   triplet {name:5s} n={int(sel.sum()):3d}  " + " ; ".join(out))
        # per-image minimum over repeats (contention only adds time), ratio of the means, bootstrap over images
        img = {}
        for r in rows:
            img.setdefault(r["index"], {}).setdefault(r["condition"], []).append(float(r["seconds"]))
        M = np.array([[min(v[c]) for c in CONDS] for v in img.values()])
        bi = np.random.default_rng(0).integers(0, len(M), (5000, len(M)))
        out = []
        for a_, b_ in PAIRS:
            ka, kb = CONDS.index(a_), CONDS.index(b_)
            bs = M[bi, ka].mean(1) / M[bi, kb].mean(1)
            out.append(f"{a_}/{b_} {M[:, ka].mean() / M[:, kb].mean():.3f} "
                       f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
        print(f"   per-image min of {len(next(iter(img.values()))[CONDS[0]])} repeats: " + " ; ".join(out))
        if not (d / "parity.csv").exists():  # --eval-all runs: accuracy is scored by fast_full_score.py
            continue
        par = list(csv.DictReader((d / "parity.csv").open()))
        f = lambda k: np.array([float(r[k]) for r in par])
        for tag in ("absrel", "ls_absrel"):
            if f"{tag}_fast_pair" not in par[0]:
                continue
            diff = 100 * (f(f"{tag}_fast_pair") - f(f"{tag}_plain_pair"))
            o = np.argsort(-np.abs(diff))
            print(f"   parity {tag}: fast pair {100 * f(f'{tag}_fast_pair').mean():.3f}%, plain pair "
                  f"{100 * f(f'{tag}_plain_pair').mean():.3f}%, mean diff {diff.mean():+.3f}%p, median "
                  f"{np.median(diff):+.3f}%p, largest {diff[o[0]]:+.2f}%p (index {par[o[0]]['index']}), "
                  f"mean without it {np.delete(diff, o[0]).mean():+.3f}%p")
        print(f"   parity mean abs diff: first {f('first_mad').mean():.4f}, second {f('second_mad').mean():.4f}, "
              f"stage-1 vs stage-2 yardstick {f('second_stage1_vs_stage2_mad').mean():.4f}")


if __name__ == "__main__":
    main()
