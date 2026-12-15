"""Offline (CPU, no inference): at which step between the two-number law and the measured pair AbsRel do Stage-1
second members pull ahead of the law? (folder 27; evaluation sets, uniform mean, variants of folder 26)

Per image and second member, with e = per-pixel log error after a member's own least-squares alignment to GT:
  ss_b, ss_v, cov      mean e_b^2, mean e_v^2, mean e_b e_v
  ss_pair, l1_pair     mean e_p^2 and mean |e_p| of the actual pair (second aligned to first, mean, aligned to GT)
  l1_b, ab_b, ab_v, ab_pair, rho
Domain-level ladder (images weighted equally), change of pair error vs first member in %:
  S0 law(q = AbsRel ratio, rho = median per-image)       S1 law(q = AbsRel ratio, rho pooled)
  S2 law(q = RMS ratio, rho pooled)  == RMS of the mean of the two GT-aligned members (identity)
  S3 RMS log error of the actual pair   S4 mean |log error| of the actual pair   S5 AbsRel of the actual pair

Usage: python -m methods.analysis.correlation.law_gap [--workers 24] [--limit N] [--from-run RUN_DIR]
"""

from __future__ import annotations

import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.ensemble.ensemble_gain as eg  # noqa: E402
from methods.analysis.correlation.eval_law import DOMAINS, FIRST, RUNS  # noqa: E402

FIELDS = ["dataset", "domain", "index", "variant", "ss_b", "ss_v", "cov", "ss_pair", "l1_b", "l1_pair", "ab_b", "ab_v",
          "ab_pair", "rho"]
STEPS = ["S0", "S1", "S2", "S3", "S4", "S5"]


def work(job):
    import numpy as np
    from methods.inference.ensemble import align

    i, rgb = job
    dataset = eg.G["dataset"]
    preds = {}
    for run in RUNS[dataset]:
        f = f"{run}/predictions/{i:04d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            preds.update({k: z[k].astype(np.float32) for k in z.files if k not in preds})
    it = eg.G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    b = preds[FIRST[dataset]]
    ab_b, e_b = eg.ls_fit(b, gt, mask, dataset)
    head = {"dataset": dataset, "index": i, "ss_b": float(np.mean(e_b**2)), "l1_b": float(np.mean(np.abs(e_b))), "ab_b": ab_b,
            "domain": dataset if dataset == "nyuv2" else f"diode_{'indoor' if 'indoors' in rgb else 'outdoor'}"}
    rows = []
    for v, p in preds.items():
        if v == FIRST[dataset]:
            continue
        ab_v, e_v = eg.ls_fit(p, gt, mask, dataset)
        ab_p, e_p = eg.ls_fit((b + align(p, b)) / 2, gt, mask, dataset)
        ss_v, cov = float(np.mean(e_v**2)), float(np.mean(e_b * e_v))
        rows.append({**head, "variant": v, "ss_v": ss_v, "cov": cov, "ss_pair": float(np.mean(e_p**2)),
                     "l1_pair": float(np.mean(np.abs(e_p))), "ab_v": ab_v, "ab_pair": ab_p,
                     "rho": cov / float(np.sqrt(head["ss_b"] * ss_v))})
    return rows


def compute(a, run_dir):
    from multiprocessing import Pool
    from pathlib import Path

    rows = []
    for d in RUNS:
        rgb = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{RUNS[d][0]}/metrics.csv"))}
        idx = sorted(rgb)
        if d == "diode":
            keep = {int(x) for x in Path(f"{eg.BASE}/data/test/diode_rest671.txt").read_text().split()}
            idx = [i for i in idx if i in keep]
        if a.limit:
            idx = idx[:: max(1, len(idx) // a.limit)][: a.limit]
        with Pool(a.workers, eg.init, (d,)) as pool:
            for n, out in enumerate(pool.imap(work, [(i, rgb[i]) for i in idx], chunksize=2)):
                rows += out
                if (n + 1) % 100 == 0:
                    print(f"{d} [{n + 1}/{len(idx)}]", flush=True)
    with open(run_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


def analyze(run_dir):
    import numpy as np
    import pandas as pd

    from methods.common import write_json
    from methods.analysis.correlation.two_number_law import category, law

    per = pd.read_csv(run_dir / "per_image.csv")
    rows = []
    for (dom, v), g in per.groupby(["domain", "variant"], sort=False):
        m = g[FIELDS[4:]].mean()
        q_ab, q_rms = m.ab_v / m.ab_b, np.sqrt(m.ss_v / m.ss_b)
        rho_med, rho_pool = g.rho.median(), m["cov"] / np.sqrt(m.ss_b * m.ss_v)
        rows.append({"domain": dom, "variant": v, "category": category(v), "n": len(g), "q_ab": q_ab, "q_rms": q_rms,
                     "rho_med": rho_med, "rho_pool": rho_pool, "S0": law(q_ab, rho_med), "S1": law(q_ab, rho_pool),
                     "S2": law(q_rms, rho_pool), "S3": (np.sqrt(m.ss_pair / m.ss_b) - 1) * 100,
                     "S4": (m.l1_pair / m.l1_b - 1) * 100, "S5": (m.ab_pair / m.ab_b - 1) * 100,
                     "identity": (np.sqrt((m.ss_b + m.ss_v + 2 * m["cov"]) / 4 / m.ss_b) - 1) * 100})
    s = pd.DataFrame(rows)
    s["kind"] = np.where(s.category.str.startswith("stage-1"), "stage-1", "same weights")
    s.to_csv(run_dir / "summary.csv", index=False)
    print(f"identity check, max |S2 - RMS of the mean of GT-aligned members|: {(s.S2 - s.identity).abs().max():.2e} %p")
    print("\nper variant: q_ab q_rms | rho_med rho_pool | S0 S1 S2 S3 S4 S5")
    for dom in DOMAINS:
        for _, r in s[s.domain == dom].sort_values("S5").iterrows():
            print(f"  {dom:13s} {r.variant:22s} {r.kind:12s} {r.q_ab:.3f} {r.q_rms:.3f} | {r.rho_med:.3f} {r.rho_pool:.3f} | "
                  + " ".join(f"{r[k]:+6.2f}" for k in STEPS))
    stats = {}
    print("\nmean over variants: rho_med - rho_pool | q_rms - q_ab | S0 .. S5 | S5 - S0 | S5 - S2 | step effects S0>S1 S1>S2 S2>S3 S3>S4 S4>S5")
    for kind in ("same weights", "stage-1"):
        for dom in DOMAINS + ["all"]:
            t = s[(s.kind == kind) & ((s.domain == dom) | (dom == "all"))]
            c = {"n": int(len(t)), "rho_med_minus_pool": float((t.rho_med - t.rho_pool).mean()), "q_rms_minus_ab": float((t.q_rms - t.q_ab).mean()),
                 **{k: float(t[k].mean()) for k in STEPS}, "S5_minus_S0": float((t.S5 - t.S0).mean()), "S5_minus_S2": float((t.S5 - t.S2).mean()),
                 **{f"{a}>{b}": float((t[b] - t[a]).mean()) for a, b in zip(STEPS, STEPS[1:])},
                 "S5_better_than_S0": int((t.S5 < t.S0).sum()), "S5_better_than_S2": int((t.S5 < t.S2).sum()), "S5_better_than_S3": int((t.S5 < t.S3).sum())}
            stats[f"{kind}/{dom}"] = c
            print(f"  {kind:12s} {dom:13s} n={c['n']:2d} | {c['rho_med_minus_pool']:+.3f} | {c['q_rms_minus_ab']:+.3f} | "
                  + " ".join(f"{c[k]:+6.2f}" for k in STEPS) + f" | {c['S5_minus_S0']:+.2f} | {c['S5_minus_S2']:+.2f} | "
                  + " ".join(f"{c[f'{a}>{b}']:+.2f}" for a, b in zip(STEPS, STEPS[1:]))
                  + f" | S5<S0 {c['S5_better_than_S0']} S5<S2 {c['S5_better_than_S2']} S5<S3 {c['S5_better_than_S3']}")
    A, B = stats["stage-1/all"], stats["same weights/all"]
    tail = ["S2>S3", "S3>S4", "S4>S5"]
    verdict = {"R1": A["rho_med_minus_pool"] >= 0.02 and abs(B["rho_med_minus_pool"]) <= 0.01,
               "R2": abs(A["S5_minus_S2"]) <= 0.3,
               "R3": all(abs(x[k]) <= 0.3 for x in (A, B) for k in tail),
               "R4": abs(B["S5_minus_S0"]) <= 0.3 and abs(B["S5_minus_S2"]) <= 0.3}
    print("\nverdicts:", {k: "pass" if v else "FAIL" for k, v in verdict.items()})
    write_json(run_dir / "stats.json", {"stats": stats, "verdict": {k: bool(v) for k, v in verdict.items()}})


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=24)
    pa.add_argument("--limit", type=int, default=None)
    pa.add_argument("--from-run", default=None, help="reuse per_image.csv of an earlier law_gap run (analysis only)")
    a = pa.parse_args()
    import shutil
    from pathlib import Path

    from methods.common import new_run, write_json

    run_dir = new_run("law_gap", {
        "script": "methods/analysis/correlation/law_gap.py", "source_runs": RUNS, "first_member": FIRST, "inference": "none (saved predictions)",
        "per_image_from": a.from_run, "limit": a.limit, "pair": "uniform mean, second member aligned to the first",
        "alignment": "least squares in log space on the official evaluation pixels",
        "aggregation": "images weighted equally; pooled rho = mean cov / sqrt(mean var * mean var)"})
    print(f"RUN_DIR={run_dir}", flush=True)
    if a.from_run:
        shutil.copyfile(Path(a.from_run) / "per_image.csv", run_dir / "per_image.csv")
    else:
        compute(a, run_dir)
    analyze(run_dir)
    write_json(run_dir / "status.json", {"status": "complete", "limit": a.limit})


if __name__ == "__main__":
    main()
