"""Offline (CPU, no inference): where is the error that the best 2-pass pair cannot remove?

Pair = Stage 2 + Stage 1 on the flipped input ("s1flip", folder 09), evaluation images (NYUv2 test 654, DIODE rest
671). Per-pixel log error after least-squares alignment to GT (as in folder 06) of each member and of the pair mean.
Per image: shared / member-specific split, error by within-image GT depth quintile and by metric depth range, share
of squared error that survives block averaging (8 / 32 / 128 px), share explained by a function of the predicted
value alone (20 quantile bins) and of the GT depth alone.

Usage: python -m methods.analysis.diagnostics.residual_error [--workers 32] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.ensemble.ensemble_gain as eg  # noqa: E402

MEMBERS = {"nyuv2": ("res768", "res768_wf0"), "diode": ("res1024", "res1024_wf0")}
EDGES = [2, 5, 10, 20, 40]
BLOCKS = [8, 32, 128]
FIELDS = ["dataset", "domain", "group", "index", "rgb", "absrel", "mse", "shared", "specific",
          *[f"abs_q{k}" for k in range(5)], *[f"signed_q{k}" for k in range(5)],
          *[f"rel_d{k}" for k in range(6)], *[f"pix_d{k}" for k in range(6)], *[f"block{b}" for b in BLOCKS],
          "curve_pred", "curve_gt"]


def binned(e, key, bins=20):
    """Share of sum(e^2) explained by the mean of e inside quantile bins of key."""
    import numpy as np

    idx = np.minimum((np.argsort(np.argsort(key)) * bins // len(key)), bins - 1)
    s, n = np.bincount(idx, e, bins), np.bincount(idx, minlength=bins)
    return float((s**2 / np.maximum(n, 1)).sum() / (e**2).sum())


def work(job):
    import numpy as np
    from evaluation.depth import eval as official
    from evaluation.src.util.alignment import depth2log_space
    from methods.inference.ensemble import align

    i, rgb = job
    d = eg.G["dataset"]
    preds = {}
    for run in eg.RUNS[d]:
        f = f"{run}/predictions/{i:04d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            preds.update({k: z[k].astype(np.float32) for k in MEMBERS[d] if k in z.files and k not in preds})
    it = eg.G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    a, b = (preds[k] for k in MEMBERS[d])
    p = (a + align(b, a)) / 2
    (_, ea), (_, eb), (absrel, e) = (eg.ls_fit(x, gt, mask, d) for x in (a, b, p))
    g, m, pr = official._resize_for_ppd_protocol(gt, mask, p, d)
    m = official._apply_diode_gradient_filter(g, official._apply_ppd_mask(g, m, d), d)
    gl, pos = depth2log_space(g, return_mask=True)
    m &= pos
    y, x, depth = gl[m].astype(np.float64), pr[m].astype(np.float64), g[m]
    sse = (e**2).sum()
    parts = rgb.split("/")
    row = {"dataset": d, "index": i, "rgb": rgb, "absrel": absrel, "mse": sse / len(e),
           "domain": d if d == "nyuv2" else f"diode_{'indoor' if 'indoors' in rgb else 'outdoor'}",
           "group": "/".join(parts[:3]) if d == "diode" else parts[1],
           "shared": float(np.mean(((ea + eb) / 2) ** 2)), "specific": float(np.mean(((ea - eb) / 2) ** 2)),
           "curve_pred": binned(e, x), "curve_gt": binned(e, y)}
    q = np.minimum(np.argsort(np.argsort(y)) * 5 // len(y), 4)
    n = np.bincount(q, minlength=5)
    for k in range(5):
        row[f"abs_q{k}"] = float(np.bincount(q, np.abs(e), 5)[k] / n[k])
        row[f"signed_q{k}"] = float(np.bincount(q, e, 5)[k] / n[k])
    rel, dbin = np.abs(np.exp(e) - 1), np.digitize(depth, EDGES)
    for k in range(6):  # per-pixel means over the whole image, so that every image has equal weight
        row[f"rel_d{k}"] = float(rel[dbin == k].sum() / len(e))
        row[f"pix_d{k}"] = float((dbin == k).mean())
    emap, cnt = np.zeros(m.shape), m.astype(np.float64)
    emap[m] = e
    for blk in BLOCKS:
        h, w = (m.shape[0] // blk) * blk, (m.shape[1] // blk) * blk
        s = emap[:h, :w].reshape(h // blk, blk, w // blk, blk).sum((1, 3))
        c = cnt[:h, :w].reshape(h // blk, blk, w // blk, blk).sum((1, 3))
        row[f"block{blk}"] = float((s**2 / np.maximum(c, 1)).sum() / (emap[:h, :w] ** 2).sum())
    return row


def summarize(rows, out):
    import numpy as np

    lines = []
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        x = [r for r in rows if r["domain"] == dom]
        a = {k: np.array([float(r[k]) for r in x]) for k in FIELDS[5:]}
        w = a["mse"] / a["mse"].sum()  # error-weighted mean of per-image shares
        order = np.argsort(-a["absrel"])
        top = order[: max(1, round(len(x) * 0.10))]
        groups = sorted({r["group"] for r in x})
        gs = sorted(((sum(a["absrel"][n] for n, r in enumerate(x) if r["group"] == g) / a["absrel"].sum(),
                      sum(r["group"] == g for r in x) / len(x), g.split("/")[-1]) for g in groups), reverse=True)
        lines += [f"\n{dom}: n={len(x)}, pair AbsRel (LS) {a['absrel'].mean():.5f}, RMS log error {np.sqrt(a['mse'].mean()):.4f}",
                  f"  1 shared share of member squared error: {a['shared'].sum() / (a['shared'] + a['specific']).sum() * 100:.1f}% "
                  f"(median image {np.median(a['shared'] / (a['shared'] + a['specific'])) * 100:.1f}%)",
                  f"  2 top 10% images ({len(top)}) hold {a['absrel'][top].sum() / a['absrel'].sum() * 100:.1f}% of the AbsRel sum; "
                  f"top 2 of {len(groups)} groups: " + ", ".join(f"{g} {s * 100:.1f}% of error with {n * 100:.1f}% of images" for s, n, g in gs[:2]),
                  "  3 mean |log error| by GT depth quintile, near to far: " + " ".join(f"{a[f'abs_q{k}'].mean():.4f}" for k in range(5))
                  + f" | far/near {a['abs_q4'].mean() / a['abs_q0'].mean():.2f} | signed: " + " ".join(f"{a[f'signed_q{k}'].mean():+.4f}" for k in range(5)),
                  "    metric range <2, 2-5, 5-10, 10-20, 20-40, >40 m: error share " + " ".join(
                      f"{a[f'rel_d{k}'].sum() / sum(a[f'rel_d{j}'].sum() for j in range(6)) * 100:.1f}%" for k in range(6))
                  + " | pixel share " + " ".join(f"{a[f'pix_d{k}'].mean() * 100:.1f}%" for k in range(6)),
                  "  4 squared error surviving block averaging (8 / 32 / 128 px): " + " / ".join(
                      f"{(a[f'block{b}'] * w).sum() * 100:.1f}%" for b in BLOCKS),
                  f"  5 explained by a function of the predicted value: {(a['curve_pred'] * w).sum() * 100:.1f}% "
                  f"(median image {np.median(a['curve_pred']) * 100:.1f}%); of the GT depth: {(a['curve_gt'] * w).sum() * 100:.1f}% "
                  f"(median image {np.median(a['curve_gt']) * 100:.1f}%)"]
    text = "\n".join(lines)
    print(text, flush=True)
    open(out, "w").write(text + "\n")


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=32)
    pa.add_argument("--limit", type=int, default=None)
    a = pa.parse_args()
    from multiprocessing import Pool
    from pathlib import Path
    from methods.common import new_run, write_json

    jobs = {}
    for d in eg.RUNS:
        rgb = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{eg.RUNS[d][0]}/metrics.csv"))}
        idx = sorted(rgb)
        if d == "diode":
            keep = {int(x) for x in Path(f"{eg.BASE}/data/test/diode_rest671.txt").read_text().split()}
            idx = [i for i in idx if i in keep]
        if a.limit:
            idx = idx[:: max(1, len(idx) // a.limit)][: a.limit]
        jobs[d] = [(i, rgb[i]) for i in idx]
    run_dir = new_run("residual_error", {
        "script": "methods/analysis/diagnostics/residual_error.py", "source_runs": eg.RUNS, "members": MEMBERS,
        "indices": {d: [i for i, _ in j] for d, j in jobs.items()}, "inference": "none (saved predictions)",
        "alignment": "least squares in log space on the official evaluation pixels",
        "depth_edges_m": EDGES, "blocks_px": BLOCKS})
    print(f"RUN_DIR={run_dir}", flush=True)
    rows = []
    for d in eg.RUNS:
        with Pool(a.workers, eg.init, (d,)) as pool:
            for n, r in enumerate(pool.imap(work, jobs[d], chunksize=4)):
                rows.append(r)
                if (n + 1) % 200 == 0:
                    print(f"{d} [{n + 1}/{len(jobs[d])}]", flush=True)
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    summarize(rows, run_dir / "summary.txt")
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
