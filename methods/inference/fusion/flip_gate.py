"""Disagreement-gated flip TTA (offline, no GPU, no ground truth at inference).

u = mean |S - aligned F| over all pixels (S = native view, F = flipped view flipped back).
If u <= tau: mean of the two views; else: S alone (two views with different global layouts
are not averaged). tau is chosen on the dev sets (max mean relative improvement over S,
averaged over the dev datasets) and then applied unchanged to the test sets.

Usage: python -m methods.inference.fusion.flip_gate
"""

from __future__ import annotations

from methods.common import ROOT as PROJECT_ROOT
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")
BASE = str(PROJECT_ROOT)
SETS = {  # name: (dataset, gt split, run dir, native view, flipped view, indices file or None, role)
    "nyu_dev": ("nyuv2", "train", "results/runs/mskim/explore_nyuv2_train_20261205T163707.503764Z",
                "res768", "res768_flip", None, "dev"),
    "diode_dev": ("diode", "test", "results/runs/mskim/explore_diode_dev_20261205T173041.935392Z",
                  "res1024", "res1024_flip", "data/dev/diode_dev100.txt", "dev"),
    "nyu_test": ("nyuv2", "test", "results/runs/mskim/explore3_nyuv2_rest_20261205T174801.735135Z",
                 "res768", "res768_flip", None, "test"),
    "diode_test": ("diode", "test", "results/runs/mskim/explore3_diode_rest_20261205T184221.997649Z",
                   "res1024", "res1024_flip", "data/test/diode_rest671.txt", "test"),
}


def main():
    import csv
    from pathlib import Path
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align, load

    per = {}
    for name, (dataset, split, run, a, b, ind, role) in SETS.items():
        screen.DATASET = dataset
        if dataset == "diode":
            os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{BASE}/cache/mskim/data"
        else:
            os.environ.pop("MARIGOLD_DEPTH_EVAL_DATASET_ROOT", None)
        data = load([f"{BASE}/{run}"])
        rgb = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{BASE}/{run}/metrics.csv"))}
        idx = sorted(data)
        if ind:
            wanted = {int(x) for x in Path(f"{BASE}/{ind}").read_text().split()}
            idx = [i for i in idx if i in wanted]
        ds = screen.gt_dataset(split)
        recs = []
        for i in idx:
            item = ds[i]
            gt = item["depth_raw_linear"].squeeze().numpy()
            mask = item["valid_mask_raw"].squeeze().numpy().astype(bool)
            S = data[i][a].astype(np.float32)
            F = align(data[i][b].astype(np.float32), S)
            recs.append({"u": float(np.abs(S - F).mean()), "S": screen.score(S, gt, mask)["absrel"],
                         "E": screen.score((S + F) / 2, gt, mask)["absrel"],
                         "outdoor": "outdoor" in rgb[i]})
        per[name] = recs
        print(name, len(recs), flush=True)

    taus = np.unique(np.concatenate([np.quantile([r["u"] for r in per[n]], np.linspace(0.5, 1, 51))
                                     for n in per if SETS[n][6] == "dev"]))
    taus = np.append(taus, np.inf)

    def gain(recs, tau, sel=None):
        R = [r for r in recs if sel is None or sel(r)]
        S = np.array([r["S"] for r in R])
        G = np.array([r["E"] if r["u"] <= tau else r["S"] for r in R])
        return (G.mean() / S.mean() - 1) * 100, np.mean([r["u"] > tau for r in R]) * 100

    dev_score = [np.mean([gain(per[n], t)[0] for n in per if SETS[n][6] == "dev"]) for t in taus]
    tau = taus[int(np.argmin(dev_score))]
    print(f"\ntau chosen on dev = {tau:.4f} (dev mean change {min(dev_score):+.2f}%)")
    print("u quantiles: " + ", ".join(f"{n} p50 {np.median([r['u'] for r in per[n]]):.3f} "
                                       f"p99 {np.quantile([r['u'] for r in per[n]], 0.99):.3f}" for n in per))
    rng = np.random.default_rng(0)
    for n, recs in per.items():
        for label, sel in (("all", None), ("indoor", lambda r: not r["outdoor"]), ("outdoor", lambda r: r["outdoor"])):
            R = [r for r in recs if sel is None or sel(r)]
            if not R or (label != "all" and SETS[n][0] == "nyuv2"):
                continue
            S = np.array([r["S"] for r in R])
            boot = rng.integers(0, len(R), (5000, len(R)))
            out = []
            for t in (np.inf, tau):
                G = np.array([r["E"] if r["u"] <= t else r["S"] for r in R])
                bb = (G[boot].mean(1) / S[boot].mean(1) - 1) * 100
                out.append(f"{(G.mean() / S.mean() - 1) * 100:+6.2f}% [{np.percentile(bb, 2.5):+6.2f},"
                           f"{np.percentile(bb, 97.5):+6.2f}]")
            print(f"{n:10s} {label:7s} n={len(R):3d}  vs single view: always-average {out[0]}   "
                  f"gated {out[1]}  (single used for {gain(recs, tau, sel)[1]:.1f}%)")


if __name__ == "__main__":
    main()
