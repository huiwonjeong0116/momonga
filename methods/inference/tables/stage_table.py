"""Stage-1 / Stage-2 combinations from an explore8.py run (offline, no GPU).

Rows (each member least-squares aligned to the first, as in every ensemble of this project):
  single views, weight interpolations (wiT), output ensembles of Stage 2, its flip, Stage 1 and its flip, and
  output-space extrapolation  y2 + w (y2 - a(y1))  (a = LS alignment of Stage 1 to Stage 2; w = -0.5 is the mean).
Change vs Stage 2 alone and vs Stage-2 flip TTA, paired bootstrap 95% CI. Also the error correlation of member
pairs: per image, Pearson correlation over valid pixels of the log errors of the two members after each is
evaluated (RANSAC-aligned to GT) separately; median over images. A second member helps only if its correlation
is low enough for its accuracy (equal accuracy: gain of the mean grows as the correlation falls below 1).

Usage: python -m methods.inference.tables.stage_table RUN --dataset nyuv2 --split train --b res768
       python -m methods.inference.tables.stage_table RUN --dataset diode --split test --b res1024 --indices FILE
"""

from __future__ import annotations

from methods.common import ROOT as PROJECT_ROOT
import argparse
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("run")
    pa.add_argument("--dataset", default="nyuv2")
    pa.add_argument("--split", default="train")
    pa.add_argument("--b", default="res768")
    pa.add_argument("--indices", default=None)
    a = pa.parse_args()
    from pathlib import Path
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align
    from methods.evaluation import evaluate_ppd

    if a.dataset == "diode":
        os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{PROJECT_ROOT}/cache/mskim/data"
    screen.DATASET = a.dataset
    b = a.b
    S2, F2, S1, F1 = b, f"{b}_flip", f"{b}_wi0", f"{b}_wf0"
    preds = {}
    for f in sorted(Path(a.run, "predictions").glob("*.npz")):
        z = np.load(f)
        preds[int(f.stem)] = {k: z[k].astype(np.float32) for k in z.files}
    idx = sorted(preds)
    if a.indices:
        keep = {int(x) for x in Path(a.indices).read_text().split()}
        idx = [i for i in idx if i in keep]
    have = set(preds[idx[0]])
    interp = sorted((k for k in have if k.startswith(f"{b}_wi") and k != S1), key=lambda k: int(k.split("wi")[1]))

    def mean(*ms):
        def f(p):
            first = p[ms[0]]
            return np.mean([first] + [align(p[m], first) for m in ms[1:]], 0)
        return f

    def extra(w):
        def f(p):
            y2 = p[S2]
            return y2 + w * (y2 - align(p[S1], y2))
        return f

    rows = [("Stage 2 (official weights)", mean(S2)), ("Stage 1", mean(S1))]
    rows += [(f"weights {int(k.split('wi')[1])}% of the way to Stage 2", mean(k)) for k in interp]
    rows += [("Stage 2 + flip (flip TTA)", mean(S2, F2)), ("Stage 1 + flip", mean(S1, F1)),
             ("Stage 2 + Stage 1", mean(S2, S1)),
             ("Stage 2 + flip + Stage 1", mean(S2, F2, S1)),
             ("Stage 2 + flip + Stage 1 + flip", mean(S2, F2, S1, F1))]
    rows += [(f"output extrapolation w={w:+.2f}", extra(w)) for w in (0.25, 0.5, 1.0)]
    ds = screen.gt_dataset("train" if a.split == "train" else "test")
    res = {label: [] for label, _ in rows}
    corr = {"Stage 2 vs its flip": [], "Stage 2 vs Stage 1": [], "Stage 1 vs its flip": [],
            "Stage 2 flip TTA vs Stage 1 flip TTA": []}
    for i in idx:
        it = ds[i]
        gt = it["depth_raw_linear"].squeeze().numpy()
        mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
        p = preds[i]
        for label, fn in rows:
            s = screen.score(fn(p), gt, mask)
            res[label].append((s["absrel"], s["delta1"]))
        err = {}
        for name, x in (("s2", p[S2]), ("f2", p[F2]), ("s1", p[S1]), ("f1", p[F1]),
                        ("t2", mean(S2, F2)(p)), ("t1", mean(S1, F1)(p))):
            r = evaluate_ppd(x, gt, mask, a.dataset)
            m = r.mask
            err[name] = np.log(np.clip(r.aligned_depth[m], 1e-6, None)) - np.log(np.clip(r.gt[m], 1e-6, None))
        for key, (u, v) in zip(corr, (("s2", "f2"), ("s2", "s1"), ("s1", "f1"), ("t2", "t1"))):
            corr[key].append(float(np.corrcoef(err[u], err[v])[0, 1]))
    rng = np.random.default_rng(0)
    n = len(idx)
    boot = rng.integers(0, n, (5000, n))
    print(f"{a.dataset} {a.split} n={n}  (AbsRel x100, delta1 %, change in % with 95% CI)")
    for label, _ in rows:
        x = np.array(res[label])
        cells = []
        for ref in ("Stage 2 (official weights)", "Stage 2 + flip (flip TTA)"):
            r = np.array(res[ref])[:, 0]
            bb = (x[boot, 0].mean(1) / r[boot].mean(1) - 1) * 100
            lo, hi = np.percentile(bb, [2.5, 97.5])
            tag = "better" if hi < 0 else "worse" if lo > 0 else ""
            cells.append(f"{(x[:, 0].mean() / r.mean() - 1) * 100:+6.2f}% [{lo:+6.2f}, {hi:+6.2f}] {tag:6s}")
        print(f"  {label:40s} AbsRel {x[:, 0].mean() * 100:5.2f}  d1 {x[:, 1].mean() * 100:6.2f}  "
              f"vs Stage 2 {cells[0]}  vs flip TTA {cells[1]}", flush=True)
    print("error correlation of member pairs (median over images [25%, 75%]):")
    for k, v in corr.items():
        print(f"  {k:40s} {np.median(v):.3f} [{np.percentile(v, 25):.3f}, {np.percentile(v, 75):.3f}]")


if __name__ == "__main__":
    main()
