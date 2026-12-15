"""Offline (CPU, no inference): how much can weighted averaging or per-image selection add to uniform averaging?

Members (saved raw predictions of methods/inference test runs): Stage 2, Stage 2 flip, Stage 1, Stage 1 flip.
Pools: flip2 = Stage 2 + flip, stage2 = Stage 2 + Stage 1, four = all. For every pool:
  uniform        mean of the members (the project's current ensemble)
  unified_*      one weight vector for all domains (nyuv2, diode_indoor, diode_outdoor)
  domain_*       one weight vector per domain (= a perfect indoor/outdoor gate)
  image_weights  per-image optimal weights (GT; upper bound of any per-image gate over convex weights)
  image_select   per-image best single member (GT; upper bound of per-image selection)
Fixed weights minimise the covariance-model error of folder 06 (w >= 0, sum 1); *_fit = fitted and scored on the
same images (upper bound), *_cv = 10-fold cross-validation over groups (DIODE scan, NYU scene).
Every weighted ensemble is then actually built and scored (least squares and official PPD log RANSAC).

Usage: python -m methods.analysis.selection.weight_bound [--workers 16] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import json
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from methods.analysis.ensemble.ensemble_gain import BASE, G, RUNS, init, ls_fit  # noqa: E402

MEMBERS = {d: [b, f"{b}_flip", f"{b}_wi0", f"{b}_wf0"] for d, b in (("nyuv2", "res768"), ("diode", "res1024"))}
POOLS = {"flip2": [0, 1], "stage2": [0, 2], "four": [0, 1, 2, 3]}
DOMAINS = ["nyuv2", "diode_indoor", "diode_outdoor"]


def load(dataset, i):
    import numpy as np

    preds = {}
    for run in RUNS[dataset]:
        f = f"{run}/predictions/{i:04d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            preds.update({k: z[k].astype(np.float32) for k in z.files if k in MEMBERS[dataset] and k not in preds})
    it = G["ds"][i]
    return ([preds[m] for m in MEMBERS[dataset]], it["depth_raw_linear"].squeeze().numpy(),
            it["valid_mask_raw"].squeeze().numpy().astype(bool))


def stats(i):
    """Second moments of the members' log errors and the single-member scores of one image."""
    import numpy as np

    dataset = G["dataset"]
    preds, gt, mask = load(dataset, i)
    fits = [ls_fit(p, gt, mask, dataset) for p in preds]
    E = np.stack([e for _, e in fits])
    return {"index": i, "C": E @ E.T / E.shape[1], "ls": [a for a, _ in fits],
            "off": [G["screen"].score(p, gt, mask)["absrel"] for p in preds]}


def score(job):
    """Build and score the weighted ensembles of one image: job = (index, {label: weights over the 4 members})."""
    import numpy as np
    from methods.inference.ensemble import align

    i, weights = job
    dataset = G["dataset"]
    preds, gt, mask = load(dataset, i)
    aligned = [preds[0]] + [align(p, preds[0]) for p in preds[1:]]
    out = {}
    for label, w in weights.items():
        p = sum(wk * a for wk, a in zip(w, aligned) if wk > 0)
        out[label] = (ls_fit(p, gt, mask, dataset)[0], G["screen"].score(p, gt, mask)["absrel"])
    return i, out


def fit(items, pool, by_domain):
    """Weights on the simplex minimising the mean over domains of predicted AbsRel / first-member AbsRel."""
    import numpy as np
    from scipy.optimize import minimize

    C = np.stack([x["C"][np.ix_(pool, pool)] for x in items])
    a = np.array([x["ls"][0] for x in items])
    c0 = np.array([x["C"][0, 0] for x in items])
    doms = sorted({x["domain"] for x in items}) if by_domain else [None]
    sel = [np.array([d is None or x["domain"] == d for x in items]) for d in doms]

    def loss(w):
        r = a * np.sqrt(np.einsum("j,ijk,k->i", w, C, w) / c0)
        return float(np.mean([r[s].sum() / a[s].sum() for s in sel]))

    k = len(pool)
    res = minimize(loss, np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    full = np.zeros(4)
    full[pool] = np.clip(res.x, 0, None) / np.clip(res.x, 0, None).sum()
    return full


def summarize(rows, out):
    import numpy as np

    rng = np.random.default_rng(2025)
    table = []
    for dom in DOMAINS:
        x = [r for r in rows if r["domain"] == dom]
        groups = sorted({r["group"] for r in x})
        gi = np.array([groups.index(r["group"]) for r in x])
        members = [np.flatnonzero(gi == g) for g in range(len(groups))]
        boot = [np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(5000)]
        col = lambda k: np.array([float(r[k]) for r in x])
        for pool in POOLS:
            for method in ("uniform", "unified_fit", "unified_cv", "domain_fit", "domain_cv", "image_weights",
                           "image_select"):
                row = {"domain": dom, "pool": pool, "method": method, "n": len(x), "groups": len(groups)}
                for name in ("ls", "off"):
                    v, first, uni = col(f"{name}:{pool}:{method}"), col(f"{name}:first"), col(f"{name}:{pool}:uniform")
                    for tag, ref in (("first", first), ("uniform", uni)):
                        b = np.array([(v[j].mean() / ref[j].mean() - 1) * 100 for j in boot])
                        row[f"{name}_vs_{tag}"] = (v.mean() / ref.mean() - 1) * 100
                        row[f"{name}_vs_{tag}_lo"], row[f"{name}_vs_{tag}_hi"] = np.percentile(b, [2.5, 97.5])
                table.append(row)
                print(f"{dom:13s} {pool:6s} {method:13s} | LS vs first {row['ls_vs_first']:+6.2f}% "
                      f"[{row['ls_vs_first_lo']:+6.2f},{row['ls_vs_first_hi']:+6.2f}] vs uniform "
                      f"{row['ls_vs_uniform']:+6.2f}% [{row['ls_vs_uniform_lo']:+6.2f},{row['ls_vs_uniform_hi']:+6.2f}]"
                      f" | official vs first {row['off_vs_first']:+6.2f}% "
                      f"[{row['off_vs_first_lo']:+6.2f},{row['off_vs_first_hi']:+6.2f}]", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=16)
    pa.add_argument("--limit", type=int, default=None)
    a = pa.parse_args()
    from multiprocessing import Pool
    from pathlib import Path
    import numpy as np
    from scipy.optimize import minimize
    from methods.common import new_run, write_json

    idx, rgb = {}, {}
    for d in RUNS:
        rgb[d] = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{RUNS[d][0]}/metrics.csv"))}
        idx[d] = sorted(rgb[d])
    keep = {int(x) for x in Path(f"{BASE}/data/test/diode_rest671.txt").read_text().split()}
    idx["diode"] = [i for i in idx["diode"] if i in keep]
    if a.limit:  # spread over the split so that every domain appears
        idx = {d: v[:: max(1, len(v) // a.limit)][: a.limit] for d, v in idx.items()}
    run = new_run("weight_bound", {
        "script": "methods/analysis/selection/weight_bound.py", "n": {d: len(v) for d, v in idx.items()}, "indices": idx,
        "source_runs": RUNS, "members": MEMBERS, "pools": POOLS, "inference": "none (saved predictions)",
        "fit": "SLSQP on the simplex, covariance-model loss, mean over domains", "cv": "10 folds over groups",
        "official_alignment": "ppd_ransac_log", "bootstrap": "paired, groups (scan / scene), 5000, seed 2025"})
    print(f"RUN_DIR={run}", flush=True)

    items = []
    for d in RUNS:
        with Pool(a.workers, init, (d,)) as pool:
            for n, x in enumerate(pool.imap(stats, idx[d], chunksize=4)):
                path = rgb[d][x["index"]]
                parts = path.split("/")
                x.update(dataset=d, rgb=path, domain=d if d == "nyuv2" else f"diode_{'indoor' if 'indoors' in path else 'outdoor'}",
                         group="/".join(parts[:3]) if d == "diode" else parts[1])
                items.append(x)
                if (n + 1) % 100 == 0:
                    print(f"stats {d} [{n + 1}/{len(idx[d])}]", flush=True)
    groups = sorted({x["group"] for x in items})
    fold = {g: n % 10 for n, g in enumerate(groups)}

    simplex = {"type": "eq", "fun": lambda w: w.sum() - 1}
    weights, record = {(x["dataset"], x["index"]): {} for x in items}, {}
    for name, pool in POOLS.items():
        k = len(pool)
        uniform = np.zeros(4)
        uniform[pool] = 1 / k
        record[name] = {"unified_fit": fit(items, pool, True).tolist(), "domain_fit": {}}
        for dom in DOMAINS:
            record[name]["domain_fit"][dom] = fit([x for x in items if x["domain"] == dom], pool, False).tolist()
        cv_unified = {f: fit([x for x in items if fold[x["group"]] != f], pool, True) for f in range(10)}
        cv_domain = {(dom, f): fit([x for x in items if x["domain"] == dom and fold[x["group"]] != f], pool, False)
                     for dom in DOMAINS for f in range(10)}
        for x in items:
            C = x["C"][np.ix_(pool, pool)]
            res = minimize(lambda w: float(w @ C @ w) / C[0, 0], np.full(k, 1 / k), method="SLSQP",
                           bounds=[(0, 1)] * k, constraints=simplex)
            per_image = np.zeros(4)
            per_image[pool] = np.clip(res.x, 0, None) / np.clip(res.x, 0, None).sum()
            f = fold[x["group"]]
            weights[x["dataset"], x["index"]].update({
                f"{name}:uniform": uniform, f"{name}:unified_fit": np.array(record[name]["unified_fit"]),
                f"{name}:unified_cv": cv_unified[f], f"{name}:domain_fit": np.array(record[name]["domain_fit"][x["domain"]]),
                f"{name}:domain_cv": cv_domain[x["domain"], f], f"{name}:image_weights": per_image})
    write_json(run / "weights.json", record)
    print(json.dumps(record, indent=1), flush=True)

    rows = []
    for d in RUNS:
        by_index = {x["index"]: x for x in items if x["dataset"] == d}
        with Pool(a.workers, init, (d,)) as pool:
            jobs = [(i, weights[d, i]) for i in idx[d]]
            for n, (i, out) in enumerate(pool.imap(score, jobs, chunksize=4)):
                x = by_index[i]
                row = {"dataset": d, "index": i, "rgb": x["rgb"], "domain": x["domain"], "group": x["group"],
                       "ls:first": x["ls"][0], "off:first": x["off"][0]}
                for label, (ls, off) in out.items():
                    row[f"ls:{label}"], row[f"off:{label}"] = ls, off
                for name, pool_ in POOLS.items():
                    row[f"ls:{name}:image_select"] = min(x["ls"][m] for m in pool_)
                    row[f"off:{name}:image_select"] = min(x["off"][m] for m in pool_)
                for m, member in enumerate(("s2", "s2_flip", "s1", "s1_flip")):
                    row[f"ls:single:{member}"], row[f"off:single:{member}"] = x["ls"][m], x["off"][m]
                rows.append(row)
                if (n + 1) % 100 == 0:
                    print(f"score {d} [{n + 1}/{len(idx[d])}]", flush=True)
    with open(run / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows, run / "summary.csv")
    write_json(run / "status.json", {"status": "complete", "n_images": len(rows)})


if __name__ == "__main__":
    main()
