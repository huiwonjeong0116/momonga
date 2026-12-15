"""Per-image table for adaptive sampling analysis (offline, no GPU, no ground truth in features).

For each image: AbsRel / delta1 of the aligned-mean ensemble of the first k views of a fixed
view ladder (k = 1..K), and ground-truth-free disagreement / prediction statistics computed from
the first 2 and first 4 views. Saved predictions come from mskim's runs (read only).

Usage (shared env python):
  python -m methods.analysis.adaptive.collect --ladder nyu_test --out results/runs/adaptive/table_nyu_test.csv
"""

from __future__ import annotations

import argparse
import csv
import os
from methods.common import ROOT
from pathlib import Path

SHARED = Path(os.getenv("MARIGOLD_ARCHIVE", ROOT)).resolve()
os.environ.setdefault("MARIGOLD_RUN_OWNER", "sgahn")
RUNS = SHARED / "results/runs/mskim"

# name: (dataset, split, runs, ordered views, env overrides)
LADDERS = {
    "nyu_test": ("nyuv2", "test",
                 ["explore3_nyuv2_rest_20261205T174801.735135Z", "explore9_nyuv2_test_20261211T144705.073972Z"],
                 ["res768", "res768_flip", "res896", "res896_flip", "res896_c.s1", "res896_c.s1.f"], {}),
    "nyu_train": ("nyuv2", "train",
                  ["explore9_nyuv2_train_20261211T140412.689848Z"],
                  ["res768", "res768_flip", "res896", "res896_flip", "res896_c.s1", "res896_c.s1.f"], {}),
    # 795 NYU train images (all of the labeled train split), generated 2026-12-15 on GPU 0 by methods/inference/variants/explore9.py
    "nyu_train795": ("nyuv2", "train",
                     ["../sgahn/explore9_nyuv2_train_20261215T053116.285407Z"],
                     ["res768", "res768_flip", "res896", "res896_flip", "res896_c.s1", "res896_c.s1.f"], {}),
    "diode_rest": ("diode", "test",
                   ["explore3_diode_rest_20261205T184221.997649Z", "explore9_diode_rest_20261211T151709.494162Z"],
                   ["res1024", "res1024_flip", "res896", "res896_flip", "res1024_c.rp87.s1", "res1024_c.rp87.s1.f"],
                   {"MARIGOLD_DEPTH_EVAL_DATASET_ROOT": str(SHARED / "cache/mskim/data")}),
}

_DS = None


def _ds(dataset, split):
    global _DS
    if _DS is None:
        from methods.inference import screen
        screen.DATASET = dataset
        _DS = screen.gt_dataset(split)
    return _DS


def disagreement_feats(views, prefix):
    import numpy as np
    stack = np.stack(views)
    m = stack.mean(0)
    s = float(m.std()) + 1e-8
    dev = np.abs(stack - m) / s
    pix = dev.mean(0)
    f = {
        f"{prefix}u": float(np.mean([np.abs(v - m).mean() for v in views])),
        f"{prefix}u_norm": float(pix.mean()),
        f"{prefix}q50": float(np.quantile(pix, 0.5)),
        f"{prefix}q90": float(np.quantile(pix, 0.9)),
        f"{prefix}q99": float(np.quantile(pix, 0.99)),
        f"{prefix}frac05": float((pix > 0.05).mean()),
        f"{prefix}frac20": float((pix > 0.20).mean()),
        f"{prefix}corr": float(np.mean([np.corrcoef(views[0].ravel(), v.ravel())[0, 1] for v in views[1:]])),
    }
    h, w = pix.shape
    f[f"{prefix}center_ratio"] = float(pix[h // 4:3 * h // 4, w // 4:3 * w // 4].mean() / (pix.mean() + 1e-8))
    return f


def pred_feats(p):
    import numpy as np
    s = float(p.std()) + 1e-8
    z = (p - p.mean()) / s
    gy, gx = np.gradient(z)
    g = np.hypot(gx, gy)
    q = np.quantile(p, [0.01, 0.5, 0.99])
    return {
        "p_cv": float(s / (abs(p.mean()) + 1e-8)),
        "p_skew": float((z ** 3).mean()),
        "p_range": float((q[2] - q[0]) / s),
        "p_grad": float(g.mean()),
        "p_grad_q99": float(np.quantile(g, 0.99)),
        "p_lr_asym": float(abs(z[:, : z.shape[1] // 2].mean() - z[:, z.shape[1] // 2:].mean())),
        "p_tb": float(z[: z.shape[0] // 2].mean() - z[z.shape[0] // 2:].mean()),
    }


def work(args):
    i, preds, dataset, split, views = args
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align
    screen.DATASET = dataset
    item = _ds(dataset, split)[i]
    gt = item["depth_raw_linear"].squeeze().numpy()
    mask = item["valid_mask_raw"].squeeze().numpy().astype(bool)
    anchor = preds[views[0]].astype(np.float32)
    al = [anchor] + [align(preds[v].astype(np.float32), anchor) for v in views[1:]]
    row = {"i": i}
    for k in range(1, len(al) + 1):
        sc = screen.score(np.mean(al[:k], 0), gt, mask)
        row[f"absrel_{k}"] = sc["absrel"]
        row[f"delta1_{k}"] = sc["delta1"]
    for k in range(len(al)):
        row[f"single_{k}"] = screen.score(al[k], gt, mask)["absrel"]
    row.update(disagreement_feats(al[:2], "d2_"))
    row.update(disagreement_feats(al[:4], "d4_"))
    # disagreement of the new pair (views 3,4) to the first pair's ensemble
    row["d24_shift"] = float(np.abs(np.mean(al[2:4], 0) - np.mean(al[:2], 0)).mean() / (np.mean(al[:2], 0).std() + 1e-8))
    row.update(pred_feats(np.mean(al[:2], 0)))
    row["valid_frac"] = float(mask.mean())
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ladder", required=True, choices=list(LADDERS))
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    dataset, split, runs, views, env = LADDERS[a.ladder]
    for key, value in env.items():
        os.environ.setdefault(key, value)
    os.environ.setdefault("DEPTH_ASSETS_DIR", str(SHARED / "assets"))
    from multiprocessing import Pool
    from methods.inference.ensemble import load
    import numpy as np

    data = load([RUNS / r for r in runs])
    idx = sorted(i for i, d in data.items() if set(views) <= set(d))
    if a.limit:
        idx = idx[: a.limit]
    print(f"{a.ladder}: {len(idx)} images with all {len(views)} views", flush=True)
    # mean per-view time (s) from metrics.csv, for cost accounting
    times = {}
    for r in runs:
        for row in csv.DictReader(open(RUNS / r / "metrics.csv")):
            if row["condition"] in views and row["t_total"]:
                times.setdefault(row["condition"], []).append(float(row["t_total"]))
    cost = {v: float(np.mean(times[v])) if v in times else float("nan") for v in views}
    print("cost per view (s):", cost, flush=True)
    jobs = [(i, {v: data[i][v] for v in views}, dataset, split, views) for i in idx]
    with Pool(a.workers) as pool:
        rows = list(pool.imap(work, jobs, chunksize=4))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = out.with_suffix(".meta.txt")
    meta.write_text(f"ladder={a.ladder}\ndataset={dataset}\nsplit={split}\nruns={runs}\nviews={views}\ncost={cost}\nn={len(rows)}\n")
    print("wrote", out, len(rows), flush=True)


if __name__ == "__main__":
    main()
