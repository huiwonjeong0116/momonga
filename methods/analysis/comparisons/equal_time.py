"""Offline (CPU, no inference): one large pass versus two small passes, on the saved selection-set predictions.

Reference = one Stage-2 pass at the larger input (NYU res768, DIODE res1024). Each set is the uniform mean of its
members (second member aligned to the first), scored against the reference of the same run with the official
alignment and the least-squares alignment. Paired bootstrap over groups (DIODE scan, NYU scene), 5000, seed 2025.

Time = sum of the members' mean t_total divided by the reference's mean t_total, both from the source run's
metrics.csv (pre-"faster implementation" code on a shared GPU: relative comparison only; LoRA switching not included).

Usage: python -m methods.analysis.comparisons.equal_time [--workers 16] [--limit N]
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

R = f"{BASE}/results/runs/mskim"
P = "res640_c.rp130"
CONFIG = {
    "nyuv2": {"split": "train", "run": sorted(glob.glob(f"{R}/explore9_nyuv2_train_*"))[0], "ref": "res768", "sets": {
        "640p": [P], "640p+flip": [P, f"{P}.f"], "640p+s1": [P, f"{P}.s1"], "640p+s1flip": [P, f"{P}.s1.f"],
        "768+flip": ["res768", "res768_flip"], "768+s1flip": ["res768", "res768_c.s1.f"]}},
    "diode": {"split": "test", "run": sorted(glob.glob(f"{R}/explore_diode_dev_*"))[0], "ref": "res1024", "sets": {
        "768": ["res768"], "768+flip": ["res768", "res768_flip"], "896": ["res896"],
        "896+flip": ["res896", "res896_flip"], "1024+flip": ["res1024", "res1024_flip"]}},
}
FIELDS = ["dataset", "domain", "group", "index", "rgb", "set", "ls_ref", "off_ref", "ls", "off"]


def work(i):
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align

    d = G["dataset"]
    c = CONFIG[d]
    z = np.load(f"{c['run']}/predictions/{i:04d}.npz")
    it = G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    ref = z[c["ref"]].astype(np.float32)
    ls_ref, off_ref = ls_fit(ref, gt, mask, d)[0], screen.score(ref, gt, mask)["absrel"]
    rows = []
    for name, ms in c["sets"].items():
        first = z[ms[0]].astype(np.float32)
        p = np.mean([first] + [align(z[m].astype(np.float32), first) for m in ms[1:]], 0)
        rows.append({"dataset": d, "index": i, "set": name, "ls_ref": ls_ref, "off_ref": off_ref,
                     "ls": ls_fit(p, gt, mask, d)[0], "off": screen.score(p, gt, mask)["absrel"]})
    return rows


def summarize(rows, times, out):
    import numpy as np

    rng = np.random.default_rng(2025)
    table = []
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        d = dom.split("_")[0]
        for name in CONFIG[d]["sets"]:
            x = [r for r in rows if r["domain"] == dom and r["set"] == name]
            a = {k: np.array([float(r[k]) for r in x]) for k in FIELDS[6:]}
            groups = sorted({r["group"] for r in x})
            members = [np.array([n for n, r in enumerate(x) if r["group"] == g]) for g in groups]
            boot = [np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
            row = {"domain": dom, "set": name, "n": len(x), "groups": len(groups), "time_vs_ref": times[d][name]}
            for k in ("ls", "off"):
                row[k] = (a[k].mean() / a[f"{k}_ref"].mean() - 1) * 100
                row[f"{k}_lo"], row[f"{k}_hi"] = np.percentile(
                    [(a[k][j].mean() / a[f"{k}_ref"][j].mean() - 1) * 100 for j in boot], [2.5, 97.5])
                row[f"{k}_groups_better"] = sum(a[k][m].mean() < a[f"{k}_ref"][m].mean() for m in members)
            table.append(row)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    for dom in ("nyuv2", "diode_indoor", "diode_outdoor"):
        ref = CONFIG[dom.split("_")[0]]["ref"]
        print(f"\n{dom}: set | time vs one {ref} pass | LS change vs {ref} [group CI] (groups better) | official change")
        for r in (r for r in table if r["domain"] == dom):
            print(f"  {r['set']:12s} n={r['n']:3d} | {r['time_vs_ref'] * 100:4.0f}% | {r['ls']:+6.2f}% "
                  f"[{r['ls_lo']:+6.2f},{r['ls_hi']:+6.2f}] ({r['ls_groups_better']}/{r['groups']}) | {r['off']:+6.2f}% "
                  f"[{r['off_lo']:+6.2f},{r['off_hi']:+6.2f}] ({r['off_groups_better']}/{r['groups']})", flush=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=16)
    pa.add_argument("--limit", type=int, default=None)
    a = pa.parse_args()
    from multiprocessing import Pool
    import numpy as np
    from methods.common import new_run, write_json

    meta, times, jobs = {}, {}, {}
    for d, c in CONFIG.items():
        t = {}
        for r in csv.DictReader(open(f"{c['run']}/metrics.csv")):
            meta[d, int(r["index"])] = r["rgb"]
            t.setdefault(r["condition"], []).append(float(r["t_total"]))
        times[d] = {name: sum(np.mean(t[m]) for m in ms) / np.mean(t[c["ref"]]) for name, ms in c["sets"].items()}
        idx = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f"{c['run']}/predictions/*.npz"))
        jobs[d] = idx[:: max(1, len(idx) // a.limit)][: a.limit] if a.limit else idx
    run_dir = new_run("equal_time", {
        "script": "methods/analysis/comparisons/equal_time.py", "config": CONFIG, "indices": jobs, "time_vs_ref": times,
        "inference": "none (saved predictions)", "official_alignment": "ppd_ransac_log",
        "supplementary_alignment": "least squares in log space, same pixels",
        "bootstrap": "paired, groups (scan / scene), 5000, seed 2025"})
    print(f"RUN_DIR={run_dir}", flush=True)
    rows = []
    for d, c in CONFIG.items():
        with Pool(a.workers, init, (d, c["split"])) as pool:
            for out in pool.imap(work, jobs[d], chunksize=2):
                for r in out:
                    rgb = meta[d, r["index"]]
                    parts = rgb.split("/")
                    r.update(rgb=rgb, domain=d if d == "nyuv2" else f"diode_{'indoor' if 'indoors' in rgb else 'outdoor'}",
                             group="/".join(parts[:3]) if d == "diode" else parts[1])
                rows += out
        print(f"{d} done ({len(jobs[d])} images)", flush=True)
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    summarize(rows, times, run_dir / "summary.csv")
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
