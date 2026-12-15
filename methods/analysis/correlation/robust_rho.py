"""Offline (CPU, no inference): does a typical-pixel error correlation remove the Stage-1 bias of the two-number law?
(folder 28; evaluation sets, uniform mean, variants of folder 26)

Per image and second member, with e = per-pixel log error after a member's own least-squares alignment to GT:
  rho       Pearson correlation of e_first and e_second (folder 06 definition)
  rho_rank  Spearman: Pearson correlation of the within-image ranks
  rho_clip  Pearson correlation after clipping each error at the image's 90th percentile of |e|
Domain value = median over images. q, the measured pair gain and its CI come from the folder 26 run.

Usage: python -m methods.analysis.correlation.robust_rho [--workers 24] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.ensemble.ensemble_gain as eg  # noqa: E402
from methods.analysis.correlation.eval_law import FIRST, RUNS  # noqa: E402

EVAL_LAW = f"{eg.BASE}/results/runs/hwjeong/eval_law_20261215T040308.224652Z"
FIELDS = ["dataset", "domain", "index", "variant", "rho", "rho_rank", "rho_clip"]
RHOS = FIELDS[4:]


def work(job):
    import numpy as np
    from scipy.stats import rankdata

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
    corr = lambda x, y: float(np.corrcoef(x, y)[0, 1])  # noqa: E731
    clip = lambda e: np.clip(e, *(np.array([-1, 1]) * np.percentile(np.abs(e), 90)))  # noqa: E731
    e_b = eg.ls_fit(preds[FIRST[dataset]], gt, mask, dataset)[1]
    r_b, c_b = rankdata(e_b), clip(e_b)
    head = {"dataset": dataset, "index": i,
            "domain": dataset if dataset == "nyuv2" else f"diode_{'indoor' if 'indoors' in rgb else 'outdoor'}"}
    rows = []
    for v, p in preds.items():
        if v == FIRST[dataset]:
            continue
        e_v = eg.ls_fit(p, gt, mask, dataset)[1]
        rows.append({**head, "variant": v, "rho": float(np.mean(e_b * e_v) / np.sqrt(np.mean(e_b**2) * np.mean(e_v**2))),
                     "rho_rank": corr(r_b, rankdata(e_v)), "rho_clip": corr(c_b, clip(e_v))})
    return rows


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=24)
    pa.add_argument("--limit", type=int, default=None)
    a = pa.parse_args()
    from multiprocessing import Pool
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr

    from methods.common import new_run, write_json
    from methods.analysis.correlation.two_number_law import law

    run_dir = new_run("robust_rho", {
        "script": "methods/analysis/correlation/robust_rho.py", "source_runs": RUNS, "first_member": FIRST, "inference": "none (saved predictions)",
        "q_and_measured_from": EVAL_LAW, "limit": a.limit, "rho_rank": "Spearman over evaluation pixels of one image",
        "rho_clip": "Pearson after clipping each error at the image's 90th percentile of |e|", "domain_value": "median over images"})
    print(f"RUN_DIR={run_dir}", flush=True)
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
    per = pd.DataFrame(rows)[FIELDS]
    per.to_csv(run_dir / "per_image.csv", index=False)

    s = pd.read_csv(f"{EVAL_LAW}/summary.csv")[["domain", "variant", "category", "q", "rho", "measured", "lo", "hi"]].rename(columns={"rho": "rho_26"})
    s = s.merge(per.groupby(["domain", "variant"])[RHOS].median().reset_index(), on=["domain", "variant"])
    print(f"anchor: max |rho - folder 26 rho| {(s.rho - s.rho_26).abs().max():.2e}" + ("" if not a.limit else " (limit set, not comparable)"))
    for r in RHOS:
        s[f"law_{r}"] = law(s.q, s[r])
    s["kind"] = np.where(s.category.str.startswith("stage-1"), "stage-1", "same weights")
    s.to_csv(run_dir / "summary.csv", index=False)
    stats = {}
    print("\nmean rho by kind and domain: rho | rho_rank | rho_clip")
    for (kind, dom), g in s.groupby(["kind", "domain"]):
        print(f"  {kind:12s} {dom:13s} n={len(g):2d} | " + " | ".join(f"{g[r].mean():.3f}" for r in RHOS))
    print("\nlaw with each rho: mean (measured - law) by kind | Spearman over all 53 | median |diff| | sign")
    for r in RHOS:
        c = {"spearman": float(spearmanr(s[f"law_{r}"], s.measured)[0]), "median_abs_diff": float((s[f"law_{r}"] - s.measured).abs().median())}
        sig = s[(s.hi < 0) | (s.lo > 0)]
        c["sign_ok"], c["n_sig"] = int((np.sign(sig[f"law_{r}"]) == np.sign(sig.measured)).sum()), int(len(sig))
        for kind, g in s.groupby("kind"):
            gap = g.measured - g[f"law_{r}"]
            u = g[g[f"law_{r}"] <= -1]
            c[kind] = {"n": int(len(g)), "mean_gap": float(gap.mean()), "measured_better": int((gap < 0).sum()),
                       "rho_drop_vs_pearson": float((g.rho - g[r]).mean()),
                       "slope": float((u.measured * u[f"law_{r}"]).sum() / (u[f"law_{r}"] ** 2).sum()) if len(u) else None,
                       **{f"mean_gap_{dom}": float(gap[g.domain == dom].mean()) for dom in g.domain.unique()}}
        stats[r] = c
        print(f"  {r:8s} same weights {c['same weights']['mean_gap']:+.2f}%p ({c['same weights']['measured_better']}/{c['same weights']['n']} better, slope {c['same weights']['slope']:.2f})"
              f" | stage-1 {c['stage-1']['mean_gap']:+.2f}%p ({c['stage-1']['measured_better']}/{c['stage-1']['n']} better, slope {c['stage-1']['slope']:.2f})"
              f" | Spearman {c['spearman']:.3f} | {c['median_abs_diff']:.2f}%p | {c['sign_ok']}/{c['n_sig']}")
        print("           by domain: " + ", ".join(f"{kind} {k[9:]} {v:+.2f}" for kind in ("same weights", "stage-1") for k, v in c[kind].items() if k.startswith("mean_gap_")))
    base = stats["rho"]["spearman"]
    verdict = {"T1": {r: stats[r]["stage-1"]["rho_drop_vs_pearson"] - stats[r]["same weights"]["rho_drop_vs_pearson"] >= 0.01 for r in RHOS[1:]}}
    for r in RHOS[1:]:
        verdict[r] = {"T2": abs(stats[r]["stage-1"]["mean_gap"]) <= 0.3, "T3": abs(stats[r]["same weights"]["mean_gap"]) <= 0.3,
                      "T4": stats[r]["spearman"] >= base - 0.02}
    print("\nrho drop vs Pearson (same weights, stage-1):", {r: (round(stats[r]["same weights"]["rho_drop_vs_pearson"], 3), round(stats[r]["stage-1"]["rho_drop_vs_pearson"], 3)) for r in RHOS[1:]})
    print("verdicts:", verdict)
    write_json(run_dir / "stats.json", {"stats": stats, "verdict": {k: {a_: bool(b) for a_, b in v.items()} for k, v in verdict.items()}})
    write_json(run_dir / "status.json", {"status": "complete", "limit": a.limit})


if __name__ == "__main__":
    main()
