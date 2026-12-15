"""Offline analysis for folder 21 (CPU, no inference): are the released checkpoints trained with another depth
parameterisation useful ensemble members once their output is converted to log depth?

Source: the methods/inference explore10 selection runs (NYU train 100, DIODE dev 100), which hold, per image, Stage 2 (S2),
Stage 1 (S1), Disparity-base (D) and Uniform-base (U) predictions, each also on the flipped input (suffix f).
Conversion (methods/inference/variants/param_fusion.py, no ground truth): raw D -> -log(D + c), raw U -> log(U + c); c per image =
the grid value whose converted map has the smallest least-squares affine residual against S2.
Folder 08 scored D and U without this conversion; this script replaces that measurement.

Per member: solo AbsRel vs S2 and correlation of its per-pixel log error with S2's (least-squares alignment to GT).
Per set: uniform mean of the members after aligning each to S2, scored against S2 alone with the least-squares and
the official alignment; least-squares difference to the S2 + S1f pair. Paired bootstrap over groups (DIODE scan,
NYU scene), 5000 resamples, seed 2025.

Usage: python -m methods.analysis.diagnostics.other_ckpt [--workers 16] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from methods.analysis.ensemble.ensemble_gain import BASE, G, ls_fit  # noqa: E402
from methods.analysis.ensemble.variant_diversity import init  # noqa: E402

RUNS = {d: sorted(glob.glob(f"{BASE}/results/runs/mskim/explore10_{d}_{s}_*"))[-1]
        for d, s in (("nyuv2", "train"), ("diode", "dev"))}
SPLIT = {"nyuv2": "train", "diode": "test"}
FIRST = {"nyuv2": "res768", "diode": "res1024"}
KEYS = {"S2": "", "S2f": "_flip", "S1": "_c.s1", "S1f": "_c.s1.f", "D": "_c.ckdisp", "Df": "_c.ckdisp.f",
        "U": "_c.ckuni", "Uf": "_c.ckuni.f"}
SETS = {"pair": ["S2", "S1f"], "flip": ["S2", "S2f"], "four": ["S2", "S2f", "S1", "S1f"],
        "solo S1f": ["S1f"], "solo D": ["D"], "solo Df": ["Df"], "solo U": ["U"], "solo Uf": ["Uf"],
        "S2+D": ["S2", "D"], "S2+Df": ["S2", "Df"], "S2+U": ["S2", "U"], "S2+Uf": ["S2", "Uf"],
        "S2+Df+Uf": ["S2", "Df", "Uf"], "pair+Df": ["S2", "S1f", "Df"], "pair+Uf": ["S2", "S1f", "Uf"],
        "pair+D": ["S2", "S1f", "D"], "pair+U": ["S2", "S1f", "U"], "pair+S2f": ["S2", "S1f", "S2f"],
        "pair+Df+Uf": ["S2", "S1f", "Df", "Uf"], "all 8": list(KEYS)}
FIELDS = ["dataset", "domain", "group", "index", "rgb", "set", "ls_first", "off_first", "ls", "off", "rho", "c"]


def work(i):
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align
    from methods.inference.variants.param_fusion import GRID

    d = G["dataset"]
    z = np.load(f"{RUNS[d]}/predictions/{i:04d}.npz")
    it = G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    s2 = z[FIRST[d]].astype(np.float32)
    m, c_of = {"S2": s2}, {}
    for k, suffix in list(KEYS.items())[1:]:
        p = z[FIRST[d] + suffix].astype(np.float32)
        if k[0] in "DU":
            sign = -1.0 if k[0] == "D" else 1.0
            conv = {c: sign * np.log(np.clip(p + c, 1e-6, None)) for c in GRID}
            fit = {c: align(v, s2) for c, v in conv.items()}
            c_of[k] = min(GRID, key=lambda c: float(np.mean((fit[c] - s2) ** 2)))
            m[k] = fit[c_of[k]]
        else:
            m[k] = align(p, s2)
    ls_first, e_first = ls_fit(s2, gt, mask, d)
    off_first = screen.score(s2, gt, mask)["absrel"]
    rows = []
    for name, ms in SETS.items():
        p = np.mean([m[k] for k in ms], 0)
        ls, e = ls_fit(p, gt, mask, d)
        row = {"dataset": d, "index": i, "set": name, "ls_first": ls_first, "off_first": off_first, "ls": ls,
               "off": screen.score(p, gt, mask)["absrel"], "rho": "", "c": ""}
        if len(ms) == 1:
            row["rho"] = float(np.mean(e_first * e) / np.sqrt(np.mean(e_first**2) * np.mean(e**2)))
            row["c"] = c_of.get(ms[0], "")
        rows.append(row)
    return rows


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=16)
    pa.add_argument("--limit", type=int, default=None)
    a = pa.parse_args()
    from multiprocessing import Pool
    import numpy as np
    from methods.common import new_run, write_json
    from methods.inference.variants.param_fusion import GRID

    run_dir = new_run("other_ckpt", {
        "script": "methods/analysis/diagnostics/other_ckpt.py", "source_runs": RUNS, "members": {d: {k: FIRST[d] + s for k, s in KEYS.items()} for d in RUNS},
        "sets": SETS, "conversion": "D -> -log(D + c), U -> log(U + c); c per image from GRID by least-squares residual to S2 (no GT)",
        "c_grid": GRID, "inference": "none (saved predictions)", "official_alignment": "ppd_ransac_log",
        "supplementary_alignment": "least squares in log space, same pixels",
        "bootstrap": "paired, groups (scan / scene), 5000, seed 2025"})
    print(f"RUN_DIR={run_dir}", flush=True)
    rows = []
    for d, run in RUNS.items():
        meta = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{run}/metrics.csv"))}
        jobs = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f"{run}/predictions/*.npz"))[: a.limit]
        with Pool(a.workers, init, (d, SPLIT[d])) as pool:
            for out in pool.imap(work, jobs, chunksize=2):
                for r in out:
                    rgb = meta[r["index"]]
                    parts = rgb.split("/")
                    r.update(rgb=rgb, domain=d if d == "nyuv2" else f"diode_{'indoor' if 'indoors' in rgb else 'outdoor'}",
                             group="/".join(parts[:3]) if d == "diode" else parts[1])
                rows += out
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    rng = np.random.default_rng(2025)
    table = []
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        x0 = [r for r in rows if r["domain"] == dom and r["set"] == "pair"]
        groups = sorted({r["group"] for r in x0})
        members = [np.array([n for n, r in enumerate(x0) if r["group"] == g]) for g in groups]
        boot = [np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
        val = {s: {k: np.array([float(r[k]) for r in rows if r["domain"] == dom and r["set"] == s]) for k in FIELDS[6:10]}
               for s in SETS}
        print(f"\n{dom} n={len(x0)} groups={len(groups)}: set | LS vs S2 [group CI] | official vs S2 | "
              "LS difference to pair in pp [group CI] | rho with S2 (median) | c (median)")
        for s, v in val.items():
            row = {"domain": dom, "set": s, "members": "+".join(SETS[s]), "n": len(x0)}
            for k in ("ls", "off"):
                row[k] = (v[k].mean() / v[f"{k}_first"].mean() - 1) * 100
                row[f"{k}_lo"], row[f"{k}_hi"] = np.percentile(
                    [(v[k][j].mean() / v[f"{k}_first"][j].mean() - 1) * 100 for j in boot], [2.5, 97.5])
            diff = lambda j: (v["ls"][j].mean() - val["pair"]["ls"][j].mean()) / v["ls_first"][j].mean() * 100  # noqa: E731
            row["vs_pair"] = diff(slice(None))
            row["vs_pair_lo"], row["vs_pair_hi"] = np.percentile([diff(j) for j in boot], [2.5, 97.5])
            solo = [r for r in rows if r["domain"] == dom and r["set"] == s and r["rho"] != ""]
            row["rho_median"] = float(np.median([r["rho"] for r in solo])) if solo else ""
            cs = [r["c"] for r in solo if r["c"] != ""]
            row["c_median"] = float(np.median(cs)) if cs else ""
            table.append(row)
            extra = f" | rho {row['rho_median']:.3f}" if solo else ""
            extra += f" | c {row['c_median']}" if cs else ""
            print(f"  {s:11s} {row['ls']:+7.2f}% [{row['ls_lo']:+7.2f},{row['ls_hi']:+7.2f}] | {row['off']:+7.2f}% "
                  f"[{row['off_lo']:+7.2f},{row['off_hi']:+7.2f}] | {row['vs_pair']:+6.2f} "
                  f"[{row['vs_pair_lo']:+6.2f},{row['vs_pair_hi']:+6.2f}]{extra}", flush=True)
    with open(run_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
