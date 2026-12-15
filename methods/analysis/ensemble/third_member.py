"""Offline analysis for folder 18: one full-size Stage-2 pass plus one or two small passes (selection sets).

Members come from several selection-set runs of the same images (mskim explore runs and the hwjeong runs made by
folders 15 and 18); a name found in several runs is taken from the first run listed. Every set is the uniform mean
of its members after aligning each to the first, scored against the first member alone with the least-squares and
the official alignment. Paired bootstrap over groups (DIODE scan, NYU scene), 5000 resamples, seed 2025.
Time = sum of the members' mean t_total / the first member's (each from the run that produced it; shared GPU,
pre-"faster implementation" code: relative only).

Usage: python -m methods.analysis.ensemble.third_member --small-nyu res640_c.rp130 --small-diode res768_c [--workers 16]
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

RM, RH = f"{BASE}/results/runs/mskim", f"{BASE}/results/runs/hwjeong"
RUNS = {"nyuv2": sorted(glob.glob(f"{RM}/explore9_nyuv2_train_*")) + sorted(glob.glob(f"{RH}/explore9_nyuv2_train_*")),
        "diode": sorted(glob.glob(f"{RM}/explore_diode_dev_*")) + sorted(glob.glob(f"{RM}/explore9_diode_dev_*"))
        + sorted(glob.glob(f"{RH}/explore9_diode_dev_*"))}
SPLIT = {"nyuv2": "train", "diode": "test"}
FIRST = {"nyuv2": "res768", "diode": "res1024"}
SETS = {}
FIELDS = ["dataset", "domain", "group", "index", "rgb", "set", "ls_first", "off_first", "ls", "off"]


def sets_for(first, s):
    """s = small-member prefix, e.g. res640_c.rp130 (Stage 2), + .f / .s1 / .s1.f."""
    full = f"{first}_c.s1.f"
    return {"full+s1flip(full)": [first, full], "pair": [first, f"{s}.s1.f"],
            "pair+s2flip": [first, f"{s}.s1.f", f"{s}.f"], "pair+s1": [first, f"{s}.s1.f", f"{s}.s1"],
            "pair+s2": [first, f"{s}.s1.f", s], "pair+s2flip+s1": [first, f"{s}.s1.f", f"{s}.f", f"{s}.s1"]}


def work(i):
    import numpy as np
    from methods.inference import screen
    from methods.inference.ensemble import align

    d = G["dataset"]
    preds = {}
    for run in RUNS[d]:
        f = f"{run}/predictions/{i:04d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            preds.update({k: z[k].astype(np.float32) for k in z.files if k not in preds})
    it = G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    first = preds[FIRST[d]]
    ls_first, off_first = ls_fit(first, gt, mask, d)[0], screen.score(first, gt, mask)["absrel"]
    rows = []
    for name, ms in SETS[d].items():
        p = np.mean([first] + [align(preds[m], first) for m in ms[1:]], 0)
        rows.append({"dataset": d, "index": i, "set": name, "ls_first": ls_first, "off_first": off_first,
                     "ls": ls_fit(p, gt, mask, d)[0], "off": screen.score(p, gt, mask)["absrel"]})
    return rows


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--small-nyu", required=True)
    pa.add_argument("--small-diode", required=True)
    pa.add_argument("--workers", type=int, default=16)
    a = pa.parse_args()
    from multiprocessing import Pool
    import numpy as np
    from methods.common import new_run, write_json

    SETS.update(nyuv2=sets_for(FIRST["nyuv2"], a.small_nyu), diode=sets_for(FIRST["diode"], a.small_diode))
    meta, times, jobs = {}, {}, {}
    for d in RUNS:
        t = {}
        for run in RUNS[d]:
            for r in csv.DictReader(open(f"{run}/metrics.csv")):
                meta[d, int(r["index"])] = r["rgb"]
                t.setdefault((run, r["condition"]), []).append(float(r["t_total"]))
        first_of = {}
        for (run, c), v in t.items():
            first_of.setdefault(c, (run, np.mean(v)))
        ref = {run: np.mean(v) for (run, c), v in t.items() if c == FIRST[d]}
        # time of a member relative to the first member measured in the same run (falls back to the first run's)
        rel = {c: m / ref.get(run, next(iter(ref.values()))) for c, (run, m) in first_of.items()}
        times[d] = {name: sum(rel[m] for m in ms) for name, ms in SETS[d].items()}
        jobs[d] = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f"{RUNS[d][0]}/predictions/*.npz"))
    run_dir = new_run("third_member", {
        "script": "methods/analysis/ensemble/third_member.py", "source_runs": RUNS, "sets": SETS, "time_vs_first": times,
        "inference": "none (saved predictions)", "official_alignment": "ppd_ransac_log",
        "supplementary_alignment": "least squares in log space, same pixels",
        "bootstrap": "paired, groups (scan / scene), 5000, seed 2025"})
    print(f"RUN_DIR={run_dir}", flush=True)
    rows = []
    for d in RUNS:
        with Pool(a.workers, init, (d, SPLIT[d])) as pool:
            for out in pool.imap(work, jobs[d], chunksize=2):
                for r in out:
                    rgb = meta[d, r["index"]]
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
        d = dom.split("_")[0]
        x0 = [r for r in rows if r["domain"] == dom and r["set"] == "pair"]
        groups = sorted({r["group"] for r in x0})
        members = [np.array([n for n, r in enumerate(x0) if r["group"] == g]) for g in groups]
        boot = [np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
        val = {s: {k: np.array([float(r[k]) for r in rows if r["domain"] == dom and r["set"] == s]) for k in FIELDS[6:]}
               for s in SETS[d]}
        print(f"\n{dom}: set | time vs first | LS vs first [group CI] | official vs first | LS difference to pair in pp [group CI]")
        for s, v in val.items():
            row = {"domain": dom, "set": s, "members": "+".join(SETS[d][s]), "n": len(x0), "time_vs_first": times[d][s]}
            for k in ("ls", "off"):
                row[k] = (v[k].mean() / v[f"{k}_first"].mean() - 1) * 100
                row[f"{k}_lo"], row[f"{k}_hi"] = np.percentile(
                    [(v[k][j].mean() / v[f"{k}_first"][j].mean() - 1) * 100 for j in boot], [2.5, 97.5])
            diff = lambda j: (v["ls"][j].mean() - val["pair"]["ls"][j].mean()) / v["ls_first"][j].mean() * 100  # noqa: E731
            row["vs_pair"] = diff(slice(None))
            row["vs_pair_lo"], row["vs_pair_hi"] = np.percentile([diff(j) for j in boot], [2.5, 97.5])
            table.append(row)
            print(f"  {s:18s} {row['time_vs_first'] * 100:4.0f}% | {row['ls']:+6.2f}% [{row['ls_lo']:+6.2f},{row['ls_hi']:+6.2f}] | "
                  f"{row['off']:+6.2f}% [{row['off_lo']:+6.2f},{row['off_hi']:+6.2f}] | {row['vs_pair']:+6.2f} "
                  f"[{row['vs_pair_lo']:+6.2f},{row['vs_pair_hi']:+6.2f}]", flush=True)
    with open(run_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    write_json(run_dir / "status.json", {"status": "complete", "rows": len(rows)})


if __name__ == "__main__":
    main()
