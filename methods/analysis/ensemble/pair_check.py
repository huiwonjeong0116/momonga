"""Offline (CPU, no inference): evaluation-set check of the 2-pass pair picked in folder 08.

Pair under test: Stage 2 prediction + Stage 1 prediction of the horizontally flipped input ("s1flip"), uniform mean
after aligning the second member to the first. Compared on the same images with the other saved 2-pass pairs
("flip" = Stage 2 + Stage 2 flipped, "s1" = Stage 2 + Stage 1) and with the 4-pass mean of all four ("four").
Images: NYUv2 test 654, DIODE rest 671 (data/test/diode_rest671.txt). Scores: official RANSAC alignment and
least-squares alignment. Paired bootstrap over groups (DIODE scan, NYU scene), 5000 resamples, seed 2025.

Usage: python -m methods.analysis.ensemble.pair_check [--workers 16] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.ensemble.ensemble_gain as eg  # noqa: E402


def sets_for(b):
    f, s1, f1 = f"{b}_flip", f"{b}_wi0", f"{b}_wf0"
    return {"flip": [b, f], "s1": [b, s1], "s1flip": [b, f1], "four": [b, f, s1, f1]}


eg.SETS = {"nyuv2": sets_for("res768"), "diode": sets_for("res1024")}
KEYS = ["off_first", "ls_first", "off_ens", "ls_ens", "rho", "ratio_cov"]


def summarize(rows, out):
    import numpy as np

    rng = np.random.default_rng(2025)
    table = []
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        by = {s: sorted((r for r in rows if r["domain"] == dom and r["set"] == s), key=lambda r: r["index"])
              for s in eg.SETS["nyuv2"]}
        x = by["flip"]
        groups = sorted({r["group"] for r in x})
        members = [np.array([n for n, r in enumerate(x) if r["group"] == g]) for g in groups]
        boot = [np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
        a = {s: {k: np.array([float(r[k]) for r in by[s]]) for k in KEYS} for s in by}
        for s, v in a.items():
            row = {"domain": dom, "set": s, "n": len(x), "groups": len(groups), "rho_median": float(np.median(v["rho"])),
                   "pred_cov": ((v["ls_first"] * v["ratio_cov"]).sum() / v["ls_first"].sum() - 1) * 100}
            for name in ("ls", "off"):
                first, ens, ref = v[f"{name}_first"], v[f"{name}_ens"], a["flip"][f"{name}_ens"]
                row[name] = (ens.mean() / first.mean() - 1) * 100
                row[f"{name}_lo"], row[f"{name}_hi"] = np.percentile(
                    [(ens[j].mean() / first[j].mean() - 1) * 100 for j in boot], [2.5, 97.5])
                row[f"{name}_groups_better"] = sum(ens[m].mean() < first[m].mean() for m in members)
                row[f"{name}_vs_flip"] = (ens.mean() - ref.mean()) / first.mean() * 100
                row[f"{name}_vs_flip_lo"], row[f"{name}_vs_flip_hi"] = np.percentile(
                    [(ens[j].mean() - ref[j].mean()) / first[j].mean() * 100 for j in boot], [2.5, 97.5])
            table.append(row)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    for name, title in (("ls", "least-squares alignment"), ("off", "official alignment")):
        print(f"\n{title}: change vs one Stage-2 pass [group CI] (groups better) | difference vs flip pair in pp [group CI]")
        for r in table:
            print(f"  {r['domain']:13s} {r['set']:6s} n={r['n']:3d} rho {r['rho_median']:.3f} pred {r['pred_cov']:+6.2f}% | "
                  f"{r[name]:+6.2f}% [{r[f'{name}_lo']:+6.2f},{r[f'{name}_hi']:+6.2f}] "
                  f"({r[f'{name}_groups_better']}/{r['groups']}) | {r[f'{name}_vs_flip']:+6.2f} "
                  f"[{r[f'{name}_vs_flip_lo']:+6.2f},{r[f'{name}_vs_flip_hi']:+6.2f}]", flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=16)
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
        if a.limit:  # spread over the split so that every domain appears
            idx = idx[:: max(1, len(idx) // a.limit)][: a.limit]
        jobs[d] = [(i, rgb[i]) for i in idx]
    run_dir = new_run("pair_check", {
        "script": "methods/analysis/ensemble/pair_check.py", "source_runs": eg.RUNS, "sets": eg.SETS,
        "indices": {d: [i for i, _ in j] for d, j in jobs.items()}, "inference": "none (saved predictions)",
        "official_alignment": "ppd_ransac_log", "supplementary_alignment": "least squares in log space, same pixels",
        "bootstrap": "paired, groups (scan / scene), 5000, seed 2025"})
    print(f"RUN_DIR={run_dir}", flush=True)
    rows = []
    for d in eg.RUNS:
        with Pool(a.workers, eg.init, (d,)) as pool:
            for n, out in enumerate(pool.imap(eg.work, jobs[d], chunksize=4)):
                for r in out:
                    parts = r["rgb"].split("/")
                    r.update(domain=d if d == "nyuv2" else f"diode_{'indoor' if 'indoors' in r['rgb'] else 'outdoor'}",
                             group="/".join(parts[:3]) if d == "diode" else parts[1])
                rows += out
                if (n + 1) % 100 == 0:
                    print(f"{d} [{n + 1}/{len(jobs[d])}]", flush=True)
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["domain", "group", *eg.FIELDS], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summarize(rows, run_dir / "summary.csv")
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
