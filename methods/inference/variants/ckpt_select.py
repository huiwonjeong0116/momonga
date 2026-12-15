"""Per-image choice between the Stage-2 and Stage-1 checkpoints by flip consistency (offline, no GT at inference).

For each checkpoint c in {S2, S1}: d_c = mean |pred_c - a(pred_c of the flipped input)| (a = LS alignment), i.e. how
much the checkpoint disagrees with itself under a horizontal flip. The checkpoint with the smaller d_c is taken as
the more confident one for that image. Rules (all members LS-aligned to S2):
  pick1      the chosen checkpoint's unflipped prediction (1 pass at test time is not possible: needs all 4)
  pickpair   mean of the chosen checkpoint's prediction and its flip
  pickmix    mean of the four, but the chosen checkpoint's two members get weight w (--w, default 0.75 total)
Reference rows: S2, S1, flip TTA (S2 + S2f), S2 + S1 (no flip), mean of four.
Change vs S2 and vs flip TTA with paired bootstrap 95% CI, all / indoor / outdoor.

Usage: python -m methods.inference.variants.ckpt_select --runs RUN [RUN ...] --indices FILE [--b res1024]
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
    pa.add_argument("--b", default="res1024")
    pa.add_argument("--w", type=float, default=0.75)
    a = pa.parse_args()
    from pathlib import Path
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align

    os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{BASE}/cache/mskim/data"
    screen.DATASET = "diode"
    b = a.b
    K = {"S2": b, "S2f": f"{b}_flip", "S1": f"{b}_wi0", "S1f": f"{b}_wf0"}
    keep = {int(x) for x in Path(a.indices).read_text().split()}
    preds, rgb = {}, {}
    for r_ in a.runs:
        for r in csv.DictReader(open(f"{r_}/metrics.csv")):
            rgb[int(r["index"])] = r["rgb"]
        for f in sorted(Path(r_, "predictions").glob("*.npz")):
            i = int(f.stem)
            if i in keep:
                z = np.load(f)
                preds.setdefault(i, {}).update({k: z[k] for k in z.files if k in K.values()})
    idx = sorted(i for i in preds if set(K.values()) <= set(preds[i]))
    ds = screen.gt_dataset("test")
    names = ["S2", "S1", "S2f", "S1f", "flip TTA", "S2 + S1", "mean4", "pick1", "pickpair", f"pickmix w={a.w}"]
    res = {n: [] for n in names}
    chose1 = []
    for i in idx:
        it = ds[i]
        gt = it["depth_raw_linear"].squeeze().numpy()
        mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
        s2 = preds[i][K["S2"]].astype(np.float32)
        m = {"S2": s2, **{k: align(preds[i][v].astype(np.float32), s2) for k, v in K.items() if k != "S2"}}
        d2 = np.abs(m["S2"] - m["S2f"]).mean()
        d1 = np.abs(m["S1"] - align(m["S1f"], m["S1"])).mean()
        c1 = d1 < d2
        chose1.append(c1)
        a_, b_ = ("S1", "S1f") if c1 else ("S2", "S2f")
        o_, p_ = ("S2", "S2f") if c1 else ("S1", "S1f")
        out = {"S2": m["S2"], "S1": m["S1"], "S2f": m["S2f"], "S1f": m["S1f"],
               "flip TTA": (m["S2"] + m["S2f"]) / 2, "S2 + S1": (m["S2"] + m["S1"]) / 2,
               "mean4": (m["S2"] + m["S2f"] + m["S1"] + m["S1f"]) / 4, "pick1": m[a_],
               "pickpair": (m[a_] + m[b_]) / 2,
               f"pickmix w={a.w}": a.w * (m[a_] + m[b_]) / 2 + (1 - a.w) * (m[o_] + m[p_]) / 2}
        for n in names:
            res[n].append(screen.score(out[n], gt, mask)["absrel"])
    R = {n: np.array(v) for n, v in res.items()}
    chose1 = np.array(chose1)
    outdoor = np.array(["outdoor" in rgb[i] for i in idx])
    rng = np.random.default_rng(0)
    print(f"n={len(idx)}; Stage 1 chosen for {chose1.mean() * 100:.0f}% of images "
          f"(indoor {chose1[~outdoor].mean() * 100:.0f}%, outdoor {chose1[outdoor].mean() * 100:.0f}%)")
    for g, sel in [("all", np.ones(len(idx), bool)), ("indoor", ~outdoor), ("outdoor", outdoor)]:
        boot = rng.integers(0, sel.sum(), (5000, sel.sum()))
        print(f"\n{g} n={sel.sum()}")
        for n in names:
            x = R[n][sel]
            cells = []
            for ref in ("S2", "flip TTA"):
                r = R[ref][sel]
                bb = (x[boot].mean(1) / r[boot].mean(1) - 1) * 100
                lo, hi = np.percentile(bb, [2.5, 97.5])
                cells.append(f"vs {ref:8s} {(x.mean() / r.mean() - 1) * 100:+6.2f}% [{lo:+6.2f}, {hi:+6.2f}]")
            print(f"  {n:16s} AbsRel {x.mean() * 100:5.2f}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
