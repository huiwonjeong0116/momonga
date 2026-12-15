"""Official metrics (PPD log RANSAC, seed 42: AbsRel and delta1) of the pair configurations recommended in folder 16,
on the evaluation images (CPU, saved predictions). Merge: first + w (align(second, first) - first).

Usage: python -m methods.analysis.selection.asym_delta1 [--workers 32]
"""

from __future__ import annotations

import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.comparisons.final_table as ft  # noqa: E402  (adds the runs that hold official_s2025 to eg.RUNS)
from methods.analysis.selection.asym_pairs import run_with  # noqa: E402

eg = ft.eg

CONFIGS = {  # name: (second member or None, weight)
    "nyuv2": ("res768", {"official": ("official_s2025", None, 0), "single": ("res768", None, 0),
                         "s1flip": ("res768", "res768_wf0", 0.5),
                         "pair 640 rp130 w0.5": ("res768", "res640_c.rp130.s1.f", 0.5),
                         "pair 576 rp133 w0.3": ("res768", "res576_c.rp133.s1.f", 0.3),
                         "pair 512 rp150 w0.3": ("res768", "res512_c.rp150.s1.f", 0.3)}),
    "diode": ("res1024", {"official": ("official_s2025", None, 0), "single": ("res1024", None, 0),
                          "s1flip": ("res1024", "res1024_wf0", 0.5),
                          "pair 640 w0.5": ("res1024", "res640_c.s1.f", 0.5),
                          "pair 512 w0.3": ("res1024", "res512_c.s1.f", 0.3)}),
}


def work(job):
    import numpy as np
    from methods.inference.ensemble import align

    i, rgb = job
    d, screen = eg.G["dataset"], eg.G["screen"]
    preds = {}
    for run in eg.RUNS[d]:
        f = f"{run}/predictions/{i:04d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            preds.update({k: z[k].astype(np.float32) for k in z.files if k not in preds})
    it = eg.G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    rows = []
    for name, (a, b, w) in CONFIGS[d][1].items():
        p = preds[a] if b is None else preds[a] + w * (align(preds[b], preds[a]) - preds[a])
        m = screen.score(p, gt, mask)
        rows.append({"dataset": d, "domain": d if d == "nyuv2" else f"diode_{'indoor' if 'indoors' in rgb else 'outdoor'}",
                     "index": i, "config": name, "absrel": m["absrel"], "delta1": m["delta1"]})
    return rows


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=32)
    a = pa.parse_args()
    from multiprocessing import Pool
    from pathlib import Path
    import numpy as np
    from methods.common import new_run, write_json

    for d, pat in (("nyuv2", "explore9_nyuv2_test_*"), ("diode", "explore9_diode_rest_*")):
        for _, b, _ in CONFIGS[d][1].values():
            if b and "_c." in b:
                eg.RUNS[d] += [r for r in run_with(pat, b) if r not in eg.RUNS[d]]
    run_dir = new_run("asym_delta1", {"script": "methods/analysis/selection/asym_delta1.py", "source_runs": eg.RUNS,
                                      "configs": {d: c[1] for d, c in CONFIGS.items()},
                                      "alignment": "official ppd_ransac_log, random_state 42", "inference": "none"})
    print(f"RUN_DIR={run_dir}", flush=True)
    rows = []
    for d in eg.RUNS:
        rgb = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{eg.RUNS[d][0]}/metrics.csv"))}
        idx = sorted(rgb)
        if d == "diode":
            keep = {int(x) for x in Path(f"{eg.BASE}/data/test/diode_rest671.txt").read_text().split()}
            idx = [i for i in idx if i in keep]
        with Pool(a.workers, eg.init, (d,)) as pool:
            for out in pool.imap(work, [(i, rgb[i]) for i in idx], chunksize=2):
                rows += out
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for dom in ("nyuv2", "diode", "diode_indoor", "diode_outdoor"):
        key = "dataset" if dom in ("nyuv2", "diode") else "domain"
        x = [r for r in rows if r[key] == dom]
        base = np.mean([r["absrel"] for r in x if r["config"] == "official"])
        print(f"\n{dom}: n={len({r['index'] for r in x})} | config: AbsRel | delta1 | AbsRel change vs official")
        for c in dict.fromkeys(r["config"] for r in x):
            v = [r for r in x if r["config"] == c]
            ar, d1 = np.mean([r["absrel"] for r in v]), np.mean([r["delta1"] for r in v])
            print(f"  {c:20s} {ar * 100:.3f}% | {d1 * 100:.2f}% | {(ar / base - 1) * 100:+.2f}%", flush=True)
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
