"""Held-out test table of the main settings (absolute AbsRel and delta1, change vs official).
Offline from saved predictions (no GPU). NYU test 654; DIODE val minus dev (671), also indoor / outdoor.

Usage: python -m methods.inference.tables.best_table
"""

from __future__ import annotations

from methods.common import ROOT as PROJECT_ROOT
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")
BASE = str(PROJECT_ROOT)
R = f"{BASE}/results/runs/mskim"
SETS = {
    "nyu": ("nyuv2", [f"{R}/screen_4bit_test_20261205T073358.306225Z",
                      f"{R}/explore3_nyuv2_rest_20261205T174801.735135Z"], None,
            [("official", ["official_s2025"]), ("768 input", ["res768"]),
             ("768 + flip TTA", ["res768", "res768_flip"]),
             ("768 + 896, each + flip", ["res768", "res768_flip", "res896", "res896_flip"])]),
    "diode": ("diode", [f"{R}/screen_diode_4bit_test_20261205T103835.244175Z", f"{R}/explore3_diode_rest_20261205T184221.997649Z"],
              f"{BASE}/data/test/diode_rest671.txt",
              [("official", ["official_s2025"]), ("native (posterior mean)", ["res1024"]),
               ("native + flip TTA", ["res1024", "res1024_flip"]),
               ("native + flip, gated (tau 0.157)", "gate")]),
}
TAU = 0.157


def main():
    from pathlib import Path
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align

    rng = np.random.default_rng(0)
    for name, (dataset, runs, ind, rows) in SETS.items():
        screen.DATASET = dataset
        if dataset == "diode":
            os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{BASE}/cache/mskim/data"
        else:
            os.environ.pop("MARIGOLD_DEPTH_EVAL_DATASET_ROOT", None)
        wanted = {int(x) for x in Path(ind).read_text().split()} if ind else None
        preds, rgb = {}, {}
        for run in runs:
            for r in csv.DictReader(open(f"{run}/metrics.csv")):
                rgb[int(r["index"])] = r["rgb"]
            for f in sorted(Path(run, "predictions").glob("*.npz")):
                i = int(f.stem)
                if wanted is None or i in wanted:
                    z = np.load(f)
                    preds.setdefault(i, {}).update({k: z[k] for k in z.files if k != "channels"})
        need = {m for _, ms in rows if ms != "gate" for m in ms} | ({"res1024", "res1024_flip"} if dataset == "diode" else set())
        idx = sorted(i for i in preds if need <= set(preds[i]))
        ds = screen.gt_dataset("test")
        res = {label: [] for label, _ in rows}
        for i in idx:
            it = ds[i]
            gt = it["depth_raw_linear"].squeeze().numpy()
            mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
            for label, ms in rows:
                if ms == "gate":
                    S = preds[i]["res1024"].astype(np.float32)
                    F = align(preds[i]["res1024_flip"].astype(np.float32), S)
                    p = (S + F) / 2 if np.abs(S - F).mean() <= TAU else S
                else:
                    first = preds[i][ms[0]].astype(np.float32)
                    p = np.mean([first] + [align(preds[i][m].astype(np.float32), first) for m in ms[1:]], 0)
                s = screen.score(p, gt, mask)
                res[label].append((s["absrel"], s["delta1"]))
        groups = [("all", None)] + ([("indoor", "indoor"), ("outdoor", "outdoor")] if dataset == "diode" else [])
        for g, key in groups:
            sel = np.array([key is None or key in rgb[i] for i in idx])
            ref = np.array([a for a, _ in res["official"]])[sel]
            boot = rng.integers(0, sel.sum(), (5000, sel.sum()))
            print(f"\n{name} {g} n={sel.sum()}")
            for label, _ in rows:
                a = np.array([x for x, _ in res[label]])[sel]
                d = np.array([y for _, y in res[label]])[sel]
                b = (a[boot].mean(1) / ref[boot].mean(1) - 1) * 100
                print(f"  {label:34s} AbsRel {a.mean() * 100:5.2f}  delta1 {d.mean() * 100:6.2f}  vs official "
                      f"{(a.mean() / ref.mean() - 1) * 100:+6.2f}% [{np.percentile(b, 2.5):+6.2f}, {np.percentile(b, 97.5):+6.2f}]",
                      flush=True)


if __name__ == "__main__":
    main()
