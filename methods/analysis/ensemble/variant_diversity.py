"""Offline (CPU, no inference): which saved variant is a useful second ensemble member next to the base prediction?

For every variant saved in the methods/inference selection runs (NYU train 100, DIODE dev 100) and the base prediction of
the same run (res768 on NYU, res1024 on DIODE), per image:
  quality   = AbsRel(variant) / AbsRel(base), least-squares alignment (official value: the run's metrics.csv)
  rho       = correlation of the two per-pixel log errors after each member's own least-squares alignment to GT
  ratio_cov = RMS((e_base + e_variant) / 2) / RMS(e_base)         covariance model of folder 06
  pair      = AbsRel of mean(base, variant aligned to base), least-squares alignment (measured)
GT is used for diagnosis only. A variant name found in several runs is taken from the earliest run.

Usage: python -m methods.analysis.ensemble.variant_diversity [--workers 16] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from methods.analysis.ensemble.ensemble_gain import BASE, G, ls_fit  # noqa: E402

R = f"{BASE}/results/runs/mskim"
SOURCES = {"nyuv2": ("res768", "train", sorted(glob.glob(f"{R}/explore*_nyuv2_train_*"), key=lambda p: p.split("_")[-1])),
           "diode": ("res1024", "test", sorted(glob.glob(f"{R}/explore*_diode_dev_*"), key=lambda p: p.split("_")[-1]))}
FIELDS = ["dataset", "domain", "group", "index", "rgb", "variant", "run", "ls_base", "ls_variant", "ls_pair", "rho",
          "ratio_cov", "off_base", "off_variant"]


def init(dataset, split):
    from methods.inference import screen

    if dataset == "diode":
        os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{BASE}/cache/mskim/data"
    screen.DATASET = dataset
    G.update(dataset=dataset, ds=screen.gt_dataset(split))


def work(job):
    import numpy as np
    from methods.inference.ensemble import align

    run, i, variants = job
    dataset, base = G["dataset"], SOURCES[G["dataset"]][0]
    z = np.load(f"{run}/predictions/{i:04d}.npz")
    it = G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    b = z[base].astype(np.float32)
    ls_b, e_b = ls_fit(b, gt, mask, dataset)
    rows = []
    for v in variants:
        p = z[v].astype(np.float32)
        ls_v, e_v = ls_fit(p, gt, mask, dataset)
        sb, sv = np.sqrt(np.mean(e_b**2)), np.sqrt(np.mean(e_v**2))
        rows.append({"index": i, "variant": v, "run": os.path.basename(run), "ls_base": ls_b, "ls_variant": ls_v,
                     "ls_pair": ls_fit((b + align(p, b)) / 2, gt, mask, dataset)[0],
                     "rho": float(np.mean(e_b * e_v) / (sb * sv)),
                     "ratio_cov": float(np.sqrt(np.mean((e_b + e_v) ** 2)) / 2 / sb)})
    return rows


def summarize(rows, out):
    import numpy as np

    rng = np.random.default_rng(2025)
    table = []
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        for variant in dict.fromkeys(r["variant"] for r in rows if r["domain"] == dom):
            x = [r for r in rows if r["domain"] == dom and r["variant"] == variant]
            a = {k: np.array([float(r[k]) for r in x]) for k in FIELDS[7:]}
            groups = sorted({r["group"] for r in x})
            members = [np.array([n for n, r in enumerate(x) if r["group"] == g]) for g in groups]
            boot = [np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
            pair = np.array([(a["ls_pair"][j].mean() / a["ls_base"][j].mean() - 1) * 100 for j in boot])
            lo, hi = np.percentile(pair, [2.5, 97.5])
            table.append({
                "domain": dom, "variant": variant, "run": x[0]["run"], "n": len(x), "groups": len(groups),
                "quality_ls": (a["ls_variant"].mean() / a["ls_base"].mean() - 1) * 100,
                "quality_off": (a["off_variant"].mean() / a["off_base"].mean() - 1) * 100,
                "rho_median": float(np.median(a["rho"])),
                "pair_pred": ((a["ls_base"] * a["ratio_cov"]).sum() / a["ls_base"].sum() - 1) * 100,
                "pair_ls": (a["ls_pair"].mean() / a["ls_base"].mean() - 1) * 100, "pair_ls_lo": lo, "pair_ls_hi": hi})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        print(f"\n{dom}: variant | solo quality LS / official | rho | pair predicted | pair measured LS [group CI]")
        for r in sorted((r for r in table if r["domain"] == dom), key=lambda r: r["pair_ls"]):
            print(f"  {r['variant']:22s} n={r['n']:3d} | {r['quality_ls']:+7.1f}% / {r['quality_off']:+7.1f}% | "
                  f"{r['rho_median']:.3f} | {r['pair_pred']:+6.2f}% | {r['pair_ls']:+6.2f}% "
                  f"[{r['pair_ls_lo']:+6.2f},{r['pair_ls_hi']:+6.2f}]", flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=16)
    pa.add_argument("--limit", type=int, default=None)
    a = pa.parse_args()
    from multiprocessing import Pool
    import numpy as np
    from methods.common import new_run, write_json

    jobs, meta, used = {}, {}, {}
    for d, (base, _, runs) in SOURCES.items():
        seen, jobs[d], used[d] = set(), [], {}
        for run in runs:
            files = sorted(glob.glob(f"{run}/predictions/*.npz"))
            keys = np.load(files[0]).files
            variants = [k for k in keys if k != base and k not in seen]
            if base not in keys or not variants:
                continue
            seen.update(variants)
            used[d][os.path.basename(run)] = variants
            for r in csv.DictReader(open(f"{run}/metrics.csv")):
                meta[d, os.path.basename(run), int(r["index"]), r["condition"]] = (r["rgb"], float(r["absrel"]))
            jobs[d] += [(run, int(os.path.basename(f)[:-4]), variants) for f in files[: a.limit]]
    run_dir = new_run("variant_diversity", {
        "script": "methods/analysis/ensemble/variant_diversity.py", "variants": used, "base": {d: s[0] for d, s in SOURCES.items()},
        "gt_split": {d: s[1] for d, s in SOURCES.items()}, "inference": "none (saved predictions)",
        "alignment": "least squares in log space on the official evaluation pixels; official AbsRel from metrics.csv",
        "bootstrap": "paired, groups (scan / scene), 5000, seed 2025"})
    print(f"RUN_DIR={run_dir}", flush=True)
    rows = []
    for d, (base, split, _) in SOURCES.items():
        with Pool(a.workers, init, (d, split)) as pool:
            for n, out in enumerate(pool.imap(work, jobs[d], chunksize=2)):
                for r in out:
                    rgb, off_v = meta[d, r["run"], r["index"], r["variant"]]
                    parts = rgb.split("/")
                    r.update(dataset=d, rgb=rgb, off_variant=off_v, off_base=meta[d, r["run"], r["index"], base][1],
                             domain=d if d == "nyuv2" else f"diode_{'indoor' if 'indoors' in rgb else 'outdoor'}",
                             group="/".join(parts[:3]) if d == "diode" else parts[1])
                    rows.append(r)
                if (n + 1) % 100 == 0:
                    print(f"{d} [{n + 1}/{len(jobs[d])}]", flush=True)
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    summarize(rows, run_dir / "summary.csv")
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
