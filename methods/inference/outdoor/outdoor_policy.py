"""Outdoor-oriented aggregation and scene-type gating from saved predictions (offline, no GPU, no GT at inference).

Members (keys of saved predictions): S2 = resL, S2f = resL_flip, S1 = resL_wi0, S1f = resL_wf0 (explore8.py).
Every member is least-squares aligned to S2 before combining.
  mean2        flip TTA (S2, S2f)                        mean4   mean of the four members
  s2s1         mean of S2 and S1 (no flip)               median4 per-pixel median of the four
  pick4        per image, the member closest (mean |.|) to the per-pixel median of the four
  trim4        per pixel, mean of the four without the member farthest from the median
  gate(A|B,t)  sky fraction q = share of S2 pixels at the far end (> 0.98 of the [-1, 1] output range; sky was
               trained as +1). q > t -> policy A (treated as outdoor), else policy B. t and A are chosen on the
               selection set (--fit) and printed; --apply A,t uses them unchanged on the test set.
Reports AbsRel / delta1 and the change vs S2 and vs flip TTA (paired bootstrap 95% CI) for all / indoor / outdoor
(DIODE path names), plus how well q separates indoor from outdoor (diagnostic only; labels are not used by the
policies).

Usage: python -m methods.inference.outdoor.outdoor_policy --dataset diode --split test --indices FILE --runs RUN [RUN ...] --fit
       python -m methods.inference.outdoor.outdoor_policy ... --apply s2s1,0.05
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
    pa.add_argument("--dataset", default="diode")
    pa.add_argument("--split", default="test")
    pa.add_argument("--indices", default=None)
    pa.add_argument("--runs", nargs="+", required=True)
    pa.add_argument("--b", default="res1024")
    pa.add_argument("--fit", action="store_true")
    pa.add_argument("--apply", default=None, help="A,t chosen on the selection set")
    a = pa.parse_args()
    from pathlib import Path
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align

    if a.dataset == "diode":
        os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{BASE}/cache/mskim/data"
    screen.DATASET = a.dataset
    b = a.b
    keys = {"S2": b, "S2f": f"{b}_flip", "S1": f"{b}_wi0", "S1f": f"{b}_wf0"}
    preds, rgb = {}, {}
    for r_ in a.runs:
        for r in csv.DictReader(open(f"{r_}/metrics.csv")):
            rgb[int(r["index"])] = r["rgb"]
        for f in sorted(Path(r_, "predictions").glob("*.npz")):
            z = np.load(f)
            preds.setdefault(int(f.stem), {}).update({k: z[k] for k in z.files if k in keys.values()})
    idx = sorted(i for i in preds if set(keys.values()) <= set(preds[i]))
    if a.indices:
        keep = {int(x) for x in Path(a.indices).read_text().split()}
        idx = [i for i in idx if i in keep]
    ds = screen.gt_dataset("train" if a.split == "train" else "test")

    def members(p):
        s2 = p[keys["S2"]].astype(np.float32)
        return {"S2": s2, **{k: align(p[v].astype(np.float32), s2) for k, v in keys.items() if k != "S2"}}

    def combos(m):
        st = np.stack([m["S2"], m["S2f"], m["S1"], m["S1f"]])
        med = np.median(st, 0)
        far = np.abs(st - med).argmax(0)
        trim = (st.sum(0) - np.take_along_axis(st, far[None], 0)[0]) / 3
        pick = st[np.abs(st - med).reshape(4, -1).mean(1).argmin()]
        return {"S2": m["S2"], "mean2": (m["S2"] + m["S2f"]) / 2, "s2s1": (m["S2"] + m["S1"]) / 2,
                "mean4": st.mean(0), "median4": med, "pick4": pick, "trim4": trim}

    names = ["S2", "mean2", "s2s1", "mean4", "median4", "pick4", "trim4"]
    res = {n: [] for n in names}
    q = []
    for i in idx:
        it = ds[i]
        gt = it["depth_raw_linear"].squeeze().numpy()
        mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
        m = members(preds[i])
        q.append(float((m["S2"] > 0.98).mean()))
        c = combos(m)
        for n in names:
            s = screen.score(c[n], gt, mask)
            res[n].append((s["absrel"], s["delta1"]))
    q = np.array(q)
    R = {n: np.array(v) for n, v in res.items()}
    outdoor = np.array(["outdoor" in rgb[i] for i in idx])
    print(f"{a.dataset} {a.split} n={len(idx)}  sky fraction q: indoor median {np.median(q[~outdoor]):.3f} "
          f"[90% {np.percentile(q[~outdoor], 90):.3f}], outdoor median {np.median(q[outdoor]):.3f} "
          f"[10% {np.percentile(q[outdoor], 10):.3f}]" if outdoor.any() and (~outdoor).any() else f"n={len(idx)}")

    def gated(A, t):
        sel = q > t
        return np.where(sel[:, None], R[A], R["mean4"])

    cands = []
    if a.fit:
        for A in ("S2", "s2s1", "median4", "pick4", "trim4"):
            for t in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
                g = gated(A, t)
                cands.append((g[:, 0].mean(), A, t, (q > t)[outdoor].mean() if outdoor.any() else 0,
                              (q > t)[~outdoor].mean() if (~outdoor).any() else 0))
        cands.sort()
        print("gate fits on this set (AbsRel x100, share flagged outdoor among outdoor / indoor):")
        for s, A, t, fo, fi in cands[:8]:
            print(f"  A={A:8s} t={t:<6} AbsRel {s * 100:.3f}  flagged outdoor {fo:.2f} / indoor {fi:.2f}")
    if a.apply:
        A, t = a.apply.split(",")
        R[f"gate({A}|mean4,{t})"] = gated(A, float(t))
    elif cands:
        _, A, t, _, _ = cands[0]
        R[f"gate({A}|mean4,{t})"] = gated(A, t)
    rng = np.random.default_rng(0)
    for g, sel in [("all", np.ones(len(idx), bool)), ("indoor", ~outdoor), ("outdoor", outdoor)]:
        if not sel.any():
            continue
        boot = rng.integers(0, sel.sum(), (5000, sel.sum()))
        print(f"\n{g} n={sel.sum()}")
        for n, x in R.items():
            x = x[sel]
            cells = []
            for ref in ("S2", "mean2"):
                r = R[ref][sel][:, 0]
                bb = (x[boot, 0].mean(1) / r[boot].mean(1) - 1) * 100
                lo, hi = np.percentile(bb, [2.5, 97.5])
                cells.append(f"vs {ref:5s} {(x[:, 0].mean() / r.mean() - 1) * 100:+6.2f}% [{lo:+6.2f}, {hi:+6.2f}]")
            print(f"  {n:26s} AbsRel {x[:, 0].mean() * 100:5.2f}  d1 {x[:, 1].mean() * 100:6.2f}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
