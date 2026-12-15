"""Mean ensembles of arbitrary saved conditions (names may contain '.'), offline, no GPU.

Each set is 'label=a+b+c'; members are least-squares aligned to the first and averaged (as everywhere in this
project). Change vs --ref (a set label) with paired bootstrap 95% CI; for DIODE also indoor / outdoor.

Usage: python -m methods.inference.tables.combo_table RUN [RUN ...] --dataset nyuv2 --split train \
         --sets "flip=res768+res768_flip;four=res768+res768_flip+res768_c.s1+res768_c.s1.f" --ref flip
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
    pa.add_argument("runs", nargs="+")
    pa.add_argument("--dataset", default="nyuv2")
    pa.add_argument("--split", default="train")
    pa.add_argument("--indices", default=None)
    pa.add_argument("--sets", required=True)
    pa.add_argument("--ref", required=True)
    a = pa.parse_args()
    from pathlib import Path
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align

    if a.dataset == "diode":
        os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{BASE}/cache/mskim/data"
    screen.DATASET = a.dataset
    sets = []
    for s in a.sets.split(";"):
        label, _, body = s.partition("=")
        sets.append((label.strip(), [m.strip() for m in body.split("+")]))
    need = {m for _, ms in sets for m in ms}
    preds, rgb = {}, {}
    for r_ in a.runs:
        for r in csv.DictReader(open(f"{r_}/metrics.csv")):
            rgb[int(r["index"])] = r["rgb"]
        for f in sorted(Path(r_, "predictions").glob("*.npz")):
            z = np.load(f)
            preds.setdefault(int(f.stem), {}).update({k: z[k] for k in z.files if k in need})
    idx = sorted(i for i in preds if need <= set(preds[i]))
    if a.indices:
        keep = {int(x) for x in Path(a.indices).read_text().split()}
        idx = [i for i in idx if i in keep]
    if not idx:
        raise SystemExit(f"no image has all of {sorted(need)}")
    ds = screen.gt_dataset("train" if a.split == "train" else "test")
    res = {label: [] for label, _ in sets}
    for i in idx:
        it = ds[i]
        gt = it["depth_raw_linear"].squeeze().numpy()
        mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
        for label, ms in sets:
            first = preds[i][ms[0]].astype(np.float32)
            p = np.mean([first] + [align(preds[i][m].astype(np.float32), first) for m in ms[1:]], 0)
            s = screen.score(p, gt, mask)
            res[label].append((s["absrel"], s["delta1"]))
    R = {k: np.array(v) for k, v in res.items()}
    groups = [("all", np.ones(len(idx), bool))]
    if a.dataset == "diode":
        out = np.array(["outdoor" in rgb[i] for i in idx])
        groups += [("indoor", ~out), ("outdoor", out)]
    rng = np.random.default_rng(0)
    for g, sel in groups:
        boot = rng.integers(0, sel.sum(), (5000, sel.sum()))
        print(f"\n{a.dataset} {a.split} {g} n={sel.sum()}  (vs {a.ref})")
        r = R[a.ref][sel][:, 0]
        for label, ms in sets:
            x = R[label][sel]
            bb = (x[boot, 0].mean(1) / r[boot].mean(1) - 1) * 100
            lo, hi = np.percentile(bb, [2.5, 97.5])
            tag = "better" if hi < 0 else "worse" if lo > 0 else ""
            print(f"  {label:28s} passes {len(ms)}  AbsRel {x[:, 0].mean() * 100:5.2f}  d1 {x[:, 1].mean() * 100:6.2f}  "
                  f"{(x[:, 0].mean() / r.mean() - 1) * 100:+6.2f}% [{lo:+6.2f}, {hi:+6.2f}] {tag}", flush=True)


if __name__ == "__main__":
    main()
