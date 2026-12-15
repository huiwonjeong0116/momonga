"""Post-processing of saved predictions (CPU only, no extra network pass).

  guided   edge-aware smoothing of the prediction with the RGB image as guide
           (guided filter, He et al. ECCV 2010 / TPAMI 2013), radius r, eps
  calib    monotone cubic correction of the raw output  p -> p + a p^2 + b p^3 (p centred and scaled
           per image to [-1, 1]); a, b chosen on the selection set (grid), applied unchanged to test
  extrap   resolution extrapolation  p_hi + w (p_hi - a(p_lo)), a = LS alignment of p_lo to p_hi
           (Richardson-style; w > 0 moves further in the direction of the higher resolution)

Selection data: NYU train 100 / DIODE dev 100 (saved runs of explore2). Change vs the plain
prediction, paired bootstrap 95% CI.

Usage: python -m methods.inference.fusion.posthoc --dataset nyuv2 --split train --run RUN --cond res768 --lo res640
"""

from __future__ import annotations

from methods.common import ROOT as PROJECT_ROOT
import argparse
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "mskim")


def box(a, r):
    import numpy as np

    c = np.cumsum(np.cumsum(np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge"), 0), 1)
    return (c[2 * r + 1:, 2 * r + 1:] - c[:-2 * r - 1, 2 * r + 1:] - c[2 * r + 1:, :-2 * r - 1]
            + c[:-2 * r - 1, :-2 * r - 1]) / (2 * r + 1) ** 2


def guided(p, I, r, eps):
    """Gray-guide guided filter; p, I float64 [H, W]."""
    mI, mp = box(I, r), box(p, r)
    cov = box(I * p, r) - mI * mp
    var = box(I * I, r) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return box(a, r) * I + box(b, r)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--dataset", default="nyuv2")
    pa.add_argument("--split", default="train")
    pa.add_argument("--run", required=True)
    pa.add_argument("--cond", default="res768")
    pa.add_argument("--lo", default=None, help="lower-resolution condition for extrap")
    pa.add_argument("--indices", default=None)
    pa.add_argument("--apply", default=None, help="json of fixed settings (test): skip the grids")
    a = pa.parse_args()

    import json
    from pathlib import Path
    import numpy as np
    from PIL import Image
    from methods.common import data_dir
    from methods.inference import screen
    from methods.inference.ensemble import align, load

    screen.DATASET = a.dataset
    if a.dataset == "diode":
        os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{PROJECT_ROOT}/cache/mskim/data"
    data = load([a.run])
    import csv
    rgb = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(Path(a.run) / "metrics.csv"))}
    idx = sorted(data)
    if a.indices:
        wanted = {int(x) for x in Path(a.indices).read_text().split()}
        idx = [i for i in idx if i in wanted]
    ds = screen.gt_dataset("train" if a.split == "train" else "test")
    items = []
    for i in idx:
        it = ds[i]
        gt = it["depth_raw_linear"].squeeze().numpy()
        mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
        img = np.asarray(Image.open(data_dir() / a.dataset / rgb[i]).convert("L"), dtype=np.float64) / 255
        p = data[i][a.cond].astype(np.float64)
        lo = data[i][a.lo].astype(np.float64) if a.lo else None
        if img.shape != p.shape:
            raise RuntimeError(f"image {img.shape} vs prediction {p.shape}")
        items.append((i, gt, mask, img, p, lo))
    print(f"{len(items)} images", flush=True)
    base = np.array([screen.score(p, gt, m)["absrel"] for _, gt, m, _, p, _ in items])
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(items), (5000, len(items)))

    def report(label, vals):
        v = np.array(vals)
        b = (v[boot].mean(1) / base[boot].mean(1) - 1) * 100
        print(f"  {label:28s} {(v.mean() / base.mean() - 1) * 100:+6.2f}% "
              f"[{np.percentile(b, 2.5):+6.2f}, {np.percentile(b, 97.5):+6.2f}]", flush=True)
        return (v.mean() / base.mean() - 1) * 100

    fixed = json.loads(Path(a.apply).read_text()) if a.apply else None
    results = {}
    print(f"base {a.cond} mean AbsRel {base.mean():.5f}")
    print("guided filter (r, eps):")
    grid = [tuple(fixed["guided"])] if fixed else [(r, e) for r in (2, 4, 8, 16) for e in (1e-4, 1e-3, 1e-2)]
    for r, e in grid:
        results[f"guided_{r}_{e}"] = report(f"r={r} eps={e}", [
            screen.score(guided(p, I, r, e * float(np.var(p)) / max(float(np.var(I)), 1e-9)), gt, m)["absrel"]
            for _, gt, m, I, p, _ in items])

    def calib(p, ca, cb):
        mu, s = (p.max() + p.min()) / 2, max((p.max() - p.min()) / 2, 1e-6)
        q = (p - mu) / s
        return q + ca * q ** 2 + cb * q ** 3

    print("calibration p + a p^2 + b p^3:")
    grid = [tuple(fixed["calib"])] if fixed else [(ca, cb) for ca in (-0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2)
                                                  for cb in (-0.2, -0.1, 0, 0.1, 0.2)]
    for ca, cb in grid:
        if ca == 0 and cb == 0:
            continue
        results[f"calib_{ca}_{cb}"] = report(f"a={ca} b={cb}", [
            screen.score(calib(p, ca, cb), gt, m)["absrel"] for _, gt, m, _, p, _ in items])
    if a.lo:
        print(f"extrapolation {a.cond} + w ({a.cond} - {a.lo}):")
        grid = [fixed["extrap"]] if fixed else [-0.5, -0.25, 0.25, 0.5, 0.75, 1.0]
        for w in grid:
            results[f"extrap_{w}"] = report(f"w={w}", [
                screen.score(p + w * (p - align(lo.astype(np.float32), p.astype(np.float32))), gt, m)["absrel"]
                for _, gt, m, _, p, lo in items])
    best = {k: min((v, n) for n, v in results.items() if n.startswith(k)) for k in ("guided", "calib", "extrap")
            if any(n.startswith(k) for n in results)}
    print("best per family:", best)
    out = Path(a.run) / f"posthoc_{a.cond}{'_test' if fixed else ''}.json"
    out.write_text(json.dumps({"results": results, "best": best}, indent=1))


if __name__ == "__main__":
    main()
