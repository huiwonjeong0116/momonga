"""Fuse predictions of the disparity / linear-depth checkpoints (explore10.py) with the log-depth model (offline).

Raw outputs are 2-98 percentile normalised to [-1, 1]:  disparity D -> disp = k (D + c), linear U -> depth = k (U + c),
with an unknown per-image c >= 1 (c = 1 + 2 p2 / (p98 - p2)). Converted to log depth (up to the affine map the
evaluation removes anyway):  L_D = -log(D + c),  L_U = log(U + c).
c is chosen per image WITHOUT ground truth: the c on a log-spaced grid whose converted map has the smallest
least-squares affine residual against the official-weights log prediction (S2). Rows with a fixed c use the same c
for every image (chosen on the selection set; printed).
Single members and mean ensembles (members LS-aligned to S2), change vs S2 and vs flip TTA (paired bootstrap 95% CI),
per-pixel error correlation with S2 (log errors after RANSAC alignment to GT, median over images).

Usage: python -m methods.inference.variants.param_fusion RUN [RUN ...] --dataset nyuv2 --split train --b res768 [--indices FILE]
"""

from __future__ import annotations

from methods.common import ROOT as PROJECT_ROOT
import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")
BASE = str(PROJECT_ROOT)
GRID = [1.0005, 1.002, 1.005, 1.01, 1.02, 1.05, 1.1, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0]


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("runs", nargs="+")
    pa.add_argument("--dataset", default="nyuv2")
    pa.add_argument("--split", default="train")
    pa.add_argument("--b", default="res768")
    pa.add_argument("--indices", default=None)
    pa.add_argument("--fixed-c", default=None, help="disp,uni fixed c (e.g. from the selection set)")
    a = pa.parse_args()
    from pathlib import Path
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align
    from methods.evaluation import evaluate_ppd

    if a.dataset == "diode":
        os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{BASE}/cache/mskim/data"
    screen.DATASET = a.dataset
    b = a.b
    K = {"S2": b, "S2f": f"{b}_flip", "S1": f"{b}_c.s1", "S1f": f"{b}_c.s1.f", "D": f"{b}_c.ckdisp",
         "Df": f"{b}_c.ckdisp.f", "U": f"{b}_c.ckuni", "Uf": f"{b}_c.ckuni.f"}
    preds, rgb = {}, {}
    for r_ in a.runs:
        for r in csv.DictReader(open(f"{r_}/metrics.csv")):
            rgb[int(r["index"])] = r["rgb"]
        for f in sorted(Path(r_, "predictions").glob("*.npz")):
            z = np.load(f)
            preds.setdefault(int(f.stem), {}).update({k: z[k] for k in z.files if k in K.values()})
    idx = sorted(i for i in preds if set(K.values()) <= set(preds[i]))
    if a.indices:
        keep = {int(x) for x in Path(a.indices).read_text().split()}
        idx = [i for i in idx if i in keep]
    ds = screen.gt_dataset("train" if a.split == "train" else "test")
    conv = {"D": lambda x, c: -np.log(np.clip(x + c, 1e-6, None)), "U": lambda x, c: np.log(np.clip(x + c, 1e-6, None))}

    def resid(x, ref):
        A = np.stack([x.ravel(), np.ones(x.size)], 1)
        coef, *_ = np.linalg.lstsq(A, ref.ravel(), rcond=None)
        return float(np.mean((A @ coef - ref.ravel()) ** 2))

    fixed = None
    if a.fixed_c:
        fd, fu = (float(v) for v in a.fixed_c.split(","))
        fixed = {"D": fd, "U": fu}
    rows = ["S2", "S2 + flip", "S1", "D (c per image)", "U (c per image)", "S2 + D", "S2 + U", "S2 + D + U",
            "S2 + flip + D + flip", "S2 + flip + U + flip", "S2 + flip + S1 + flip",
            "S2, S1, D, U (each + flip)"]
    res = {r: [] for r in rows}
    gsweep = {t: {c: [] for c in GRID} for t in ("D", "U")}
    chosen = {"D": [], "U": []}
    corr = {"D": [], "U": [], "S1": [], "S2f": []}
    for i in idx:
        it = ds[i]
        gt = it["depth_raw_linear"].squeeze().numpy()
        mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
        p = {k: preds[i][v].astype(np.float32) for k, v in K.items()}
        s2 = p["S2"]
        m = {"S2": s2, "S2f": align(p["S2f"], s2), "S1": align(p["S1"], s2), "S1f": align(p["S1f"], s2)}
        for t in ("D", "U"):
            for c in GRID:  # GT-based sweep of a fixed c (for choosing one on the selection set)
                gsweep[t][c].append(screen.score(conv[t](p[t], c), gt, mask)["absrel"])
            c_img = fixed[t] if fixed else min(GRID, key=lambda c: resid(conv[t](p[t], c), s2))
            chosen[t].append(c_img)
            m[t] = align(conv[t](p[t], c_img), s2)
            cf = fixed[t] if fixed else min(GRID, key=lambda c: resid(conv[t](p[t + "f"], c), s2))
            m[t + "f"] = align(conv[t](p[t + "f"], cf), s2)
        avg = lambda *ks: np.mean([m[k] for k in ks], 0)
        out = {"S2": m["S2"], "S2 + flip": avg("S2", "S2f"), "S1": m["S1"], "D (c per image)": m["D"],
               "U (c per image)": m["U"], "S2 + D": avg("S2", "D"), "S2 + U": avg("S2", "U"),
               "S2 + D + U": avg("S2", "D", "U"), "S2 + flip + D + flip": avg("S2", "S2f", "D", "Df"),
               "S2 + flip + U + flip": avg("S2", "S2f", "U", "Uf"),
               "S2 + flip + S1 + flip": avg("S2", "S2f", "S1", "S1f"),
               "S2, S1, D, U (each + flip)": avg("S2", "S2f", "S1", "S1f", "D", "Df", "U", "Uf")}
        for r in rows:
            s = screen.score(out[r], gt, mask)
            res[r].append(s["absrel"])
        e = {}
        for k in ("S2", "D", "U", "S1", "S2f"):
            ev = evaluate_ppd(m[k], gt, mask, a.dataset)
            mm = ev.mask
            e[k] = np.log(np.clip(ev.aligned_depth[mm], 1e-6, None)) - np.log(np.clip(ev.gt[mm], 1e-6, None))
        for k in ("D", "U", "S1", "S2f"):
            corr[k].append(float(np.corrcoef(e["S2"], e[k])[0, 1]))
    R = {k: np.array(v) for k, v in res.items()}
    print(f"{a.dataset} {a.split} n={len(idx)}")
    for t in ("D", "U"):
        best = min(GRID, key=lambda c: np.mean(gsweep[t][c]))
        print(f"  {t}: c chosen per image (median {np.median(chosen[t])}); best fixed c with GT on this set: {best} "
              f"(AbsRel {np.mean(gsweep[t][best]) * 100:.2f})")
    print("  error correlation with S2 (median over images): " + ", ".join(f"{k} {np.median(v):.3f}" for k, v in corr.items()))
    groups = [("all", np.ones(len(idx), bool))]
    if a.dataset == "diode":
        out_ = np.array(["outdoor" in rgb[i] for i in idx])
        groups += [("indoor", ~out_), ("outdoor", out_)]
    rng = np.random.default_rng(0)
    for g, sel in groups:
        boot = rng.integers(0, sel.sum(), (5000, sel.sum()))
        print(f"\n{g} n={sel.sum()}")
        for r in rows:
            x = R[r][sel]
            cells = []
            for ref in ("S2", "S2 + flip"):
                rr = R[ref][sel]
                bb = (x[boot].mean(1) / rr[boot].mean(1) - 1) * 100
                lo, hi = np.percentile(bb, [2.5, 97.5])
                cells.append(f"vs {ref:9s} {(x.mean() / rr.mean() - 1) * 100:+6.2f}% [{lo:+6.2f}, {hi:+6.2f}]")
            print(f"  {r:28s} AbsRel {x.mean() * 100:5.2f}  " + "  ".join(cells), flush=True)


if __name__ == "__main__":
    main()
