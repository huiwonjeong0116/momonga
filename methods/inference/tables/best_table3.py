"""Held-out test table for the Stage-1 checkpoint ensembles (explore8.py), best_table2.py layout. No GPU.

Stage-2 predictions (resL, resL_flip) come from an earlier held-out run (--nyu-runs / --diode-runs, first run),
Stage-1 predictions (resL_wi0, resL_wf0) from the explore8.py held-out run (second run). Official default from the
screen.py held-out runs. Change vs official and vs flip TTA, paired bootstrap 95% CI. NYU test 654; DIODE val minus
dev (671), also indoor / outdoor.

Usage: python -m methods.inference.tables.best_table3 --nyu-runs RUN_S2 RUN_S1 --diode-runs RUN_S2 RUN_S1
"""

from __future__ import annotations

from methods.common import ROOT as PROJECT_ROOT
import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")
BASE = str(PROJECT_ROOT)
R = f"{BASE}/results/runs/mskim"
OFFICIAL = {"nyu": f"{R}/screen_4bit_test_20261205T073358.306225Z",
            "diode": f"{R}/screen_diode_4bit_test_20261205T103835.244175Z"}


def rows_for(b):
    s2, f2, s1, f1 = b, f"{b}_flip", f"{b}_wi0", f"{b}_wf0"
    return [("official", ["official_s2025"]), ("Stage 2 single", [s2]), ("flip TTA", [s2, f2]),
            ("Stage 1 single", [s1]), ("Stage 2 + Stage 1", [s2, s1]),
            ("Stage 2 + flip + Stage 1", [s2, f2, s1]), ("Stage 2 + flip + Stage 1 + flip", [s2, f2, s1, f1])]


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--nyu-runs", nargs=2, default=None)
    pa.add_argument("--diode-runs", nargs=2, default=None)
    a = pa.parse_args()
    from pathlib import Path
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align

    rng = np.random.default_rng(0)
    for name, dataset, runs, b, ind in [("nyu", "nyuv2", a.nyu_runs, "res768", None),
                                        ("diode", "diode", a.diode_runs, "res1024",
                                         f"{BASE}/data/test/diode_rest671.txt")]:
        if not runs:
            continue
        rows = rows_for(b)
        screen.DATASET = dataset
        if dataset == "diode":
            os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{BASE}/cache/mskim/data"
        else:
            os.environ.pop("MARIGOLD_DEPTH_EVAL_DATASET_ROOT", None)
        wanted = {int(x) for x in Path(ind).read_text().split()} if ind else None
        preds, rgb = {}, {}
        sources = [(OFFICIAL[name], {"official_s2025"}), (runs[0], {b, f"{b}_flip"}), (runs[1], {f"{b}_wi0", f"{b}_wf0"})]
        for r_, keep in sources:
            for r in csv.DictReader(open(f"{r_}/metrics.csv")):
                rgb[int(r["index"])] = r["rgb"]
            for f in sorted(Path(r_, "predictions").glob("*.npz")):
                i = int(f.stem)
                if wanted is None or i in wanted:
                    z = np.load(f)
                    preds.setdefault(i, {}).update({k: z[k] for k in z.files if k in keep})
        need = {m for _, ms in rows for m in ms}
        idx = sorted(i for i in preds if need <= set(preds[i]))
        ds = screen.gt_dataset("test")
        res = {label: [] for label, _ in rows}
        for i in idx:
            it = ds[i]
            gt = it["depth_raw_linear"].squeeze().numpy()
            mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
            for label, ms in rows:
                first = preds[i][ms[0]].astype(np.float32)
                p = np.mean([first] + [align(preds[i][m].astype(np.float32), first) for m in ms[1:]], 0)
                s = screen.score(p, gt, mask)
                res[label].append((s["absrel"], s["delta1"]))
        groups = [("all", None)] + ([("indoor", "indoor"), ("outdoor", "outdoor")] if dataset == "diode" else [])
        for g, key in groups:
            sel = np.array([key is None or key in rgb[i] for i in idx])
            boot = rng.integers(0, sel.sum(), (5000, sel.sum()))
            print(f"\n{name} {g} n={sel.sum()}")
            cols = {label: np.array(res[label])[sel] for label, _ in rows}
            for label, _ in rows:
                x = cols[label]
                cells = []
                for refname in ("official", "flip TTA"):
                    ref = cols[refname][:, 0]
                    bb = (x[boot, 0].mean(1) / ref[boot].mean(1) - 1) * 100
                    cells.append(f"vs {refname} {(x[:, 0].mean() / ref.mean() - 1) * 100:+6.2f}% "
                                 f"[{np.percentile(bb, 2.5):+6.2f}, {np.percentile(bb, 97.5):+6.2f}]")
                print(f"  {label:32s} AbsRel {x[:, 0].mean() * 100:5.2f}  delta1 {x[:, 1].mean() * 100:6.2f}  "
                      + "  ".join(cells), flush=True)


if __name__ == "__main__":
    main()
