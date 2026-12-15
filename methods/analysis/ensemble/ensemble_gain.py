"""Offline (CPU, no inference): does an error-correlation model predict the gain of every saved ensemble?

For each image and each ensemble (members = saved raw predictions of methods/inference runs):
  e_k   = log error of member k on the official evaluation pixels after its own least-squares alignment to GT
  rho   = mean pairwise correlation of the e_k
  ratio_rho = sqrt((1 + (K - 1) rho) / K)            equal-quality members, one number per ensemble
  ratio_cov = RMS(mean_k e_k) / RMS(e_first)         full second moments (members may differ in quality)
  predicted ensemble AbsRel = AbsRel(first member) * ratio
Measured: the project's ensemble (members least-squares aligned to the first, averaged) scored with the official
PPD log RANSAC and with least-squares alignment on the same pixels. GT is used for diagnosis only.

Usage: python -m methods.analysis.ensemble.ensemble_gain --dataset nyuv2|diode [--workers 8] [--limit N]
"""

from __future__ import annotations

from methods.common import ROOT as PROJECT_ROOT
import argparse
import csv
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")
BASE = str(PROJECT_ROOT)
R = f"{BASE}/results/runs/mskim"
RUNS = {
    "nyuv2": [f"{R}/explore3_nyuv2_rest_20261205T174801.735135Z", f"{R}/explore5_nyuv2_test_20261209T101356.263896Z",
              f"{R}/explore8_nyuv2_test_20261211T124036.008483Z", f"{R}/explore9_nyuv2_test_20261211T144705.073972Z"],
    "diode": [f"{R}/explore3_diode_rest_20261205T184221.997649Z", f"{R}/explore5_diode_rest_20261209T101356.261640Z",
              f"{R}/explore7_diode_rest_20261211T140345.565295Z", f"{R}/explore8_diode_rest_20261211T124036.012646Z",
              f"{R}/explore9_diode_rest_20261211T151709.494162Z"],
}


def sets_for(b, rp, rp_members):
    f, s1, f1 = f"{b}_flip", f"{b}_wi0", f"{b}_wf0"
    return {
        "flip": [b, f], "pad16": [b, f"{b}_pad16"], "ar112": [b, f"{b}_ar112"], "res896": [b, "res896"],
        "rope": [b, rp], "stage1": [b, s1], "flip_pad16": [b, f, f"{b}_pad16"],
        "multires4": [b, f, "res896", "res896_flip"], "three": [b, f, s1], "four": [b, f, s1, f1],
        "eight": [b, f, s1, f1, *rp_members],
    }


SETS = {
    "nyuv2": sets_for("res768", "res768_c.rp110", ["res896", "res896_flip", "res896_c.s1", "res896_c.s1.f"]),
    "diode": sets_for("res1024", "res1024_rp87",
                      ["res1024_c.rp87", "res1024_c.rp87.f", "res1024_c.rp87.s1", "res1024_c.rp87.s1.f"]),
}
FIELDS = ["dataset", "index", "rgb", "set", "k", "off_first", "ls_first", "off_ens", "ls_ens", "rho", "ratio_rho",
          "ratio_cov"]
G = {}


def ls_fit(pred, gt, mask, dataset):
    """(AbsRel after least-squares log alignment, per-pixel log error) on the official evaluation pixels."""
    import numpy as np
    from evaluation.depth import eval as official
    from evaluation.src.util.alignment import depth2log_space

    gt, mask, pred = official._resize_for_ppd_protocol(gt, mask, pred, dataset)
    mask = official._apply_ppd_mask(gt, mask, dataset)
    mask = official._apply_diode_gradient_filter(gt, mask, dataset)
    gl, pos = depth2log_space(gt, return_mask=True)
    m = mask & pos
    x, y = pred[m].astype(np.float64), gl[m].astype(np.float64)
    (s, b), *_ = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1), y, rcond=None)
    d = np.clip(official._clip_depth_like_ppd(np.exp(s * pred + b), gt, m), 1e-6, None)
    return float(np.mean(np.abs(d[m] - gt[m]) / gt[m])), s * x + b - y


def init(dataset):
    from methods.inference import screen

    if dataset == "diode":
        os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = f"{BASE}/cache/mskim/data"
    screen.DATASET = dataset
    G.update(dataset=dataset, ds=screen.gt_dataset("test"), screen=screen)


def work(job):
    import numpy as np
    from methods.inference.ensemble import align

    i, rgb = job
    dataset, screen = G["dataset"], G["screen"]
    preds = {}
    for run in RUNS[dataset]:
        f = f"{run}/predictions/{i:04d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            preds.update({k: z[k].astype(np.float32) for k in z.files if k not in preds})
    it = G["ds"][i]
    gt = it["depth_raw_linear"].squeeze().numpy()
    mask = it["valid_mask_raw"].squeeze().numpy().astype(bool)
    err, rows = {}, []
    first = next(iter(SETS[dataset].values()))[0]
    off_first = screen.score(preds[first], gt, mask)["absrel"]
    for label, ms in SETS[dataset].items():
        for m in ms:
            if m not in err:
                err[m] = ls_fit(preds[m], gt, mask, dataset)
        E = np.stack([err[m][1] for m in ms])
        C = E @ E.T / E.shape[1]
        sd = np.sqrt(np.diag(C))
        k = len(ms)
        rho = float(((C / np.outer(sd, sd)).sum() - k) / (k * (k - 1)))
        p = np.mean([preds[first]] + [align(preds[m], preds[first]) for m in ms[1:]], 0)
        rows.append({"dataset": dataset, "index": i, "rgb": rgb, "set": label, "k": k, "off_first": off_first,
                     "ls_first": err[first][0], "off_ens": screen.score(p, gt, mask)["absrel"],
                     "ls_ens": ls_fit(p, gt, mask, dataset)[0], "rho": rho,
                     "ratio_rho": float(np.sqrt((1 + (k - 1) * rho) / k)),
                     "ratio_cov": float(np.sqrt(C.sum()) / k / sd[0])})
    return rows


def summarize(rows, out):
    """Per domain and ensemble: measured change (official, LS) with paired bootstrap CI and the two predictions."""
    import numpy as np

    rng = np.random.default_rng(2025)
    table = []
    domains = {"nyuv2": lambda r: True, "diode_indoor": lambda r: "indoors" in r["rgb"],
               "diode_outdoor": lambda r: "outdoor" in r["rgb"]}
    for dom, keep in domains.items():
        for label in dict.fromkeys(r["set"] for r in rows):
            x = [r for r in rows if r["set"] == label and r["dataset"] == dom.split("_")[0] and keep(r)]
            if not x:
                continue
            a = {f: np.array([float(r[f]) for r in x]) for f in FIELDS[4:]}
            boot = rng.integers(0, len(x), (5000, len(x)))
            row = {"domain": dom, "set": label, "k": int(a["k"][0]), "n": len(x), "rho_median": np.median(a["rho"])}
            for name, first, ens in (("off", "off_first", "off_ens"), ("ls", "ls_first", "ls_ens")):
                row[f"{name}_measured"] = (a[ens].mean() / a[first].mean() - 1) * 100
                lo, hi = np.percentile((a[ens][boot].mean(1) / a[first][boot].mean(1) - 1) * 100, [2.5, 97.5])
                row[f"{name}_lo"], row[f"{name}_hi"] = lo, hi
            for model in ("rho", "cov"):
                row[f"pred_{model}"] = ((a["ls_first"] * a[f"ratio_{model}"]).sum() / a["ls_first"].sum() - 1) * 100
            table.append(row)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    for row in table:
        print(f"{row['domain']:13s} {row['set']:10s} K={row['k']} n={row['n']:3d} rho {row['rho_median']:.3f} | "
              f"pred rho {row['pred_rho']:+6.2f}% cov {row['pred_cov']:+6.2f}% | "
              f"LS {row['ls_measured']:+6.2f}% [{row['ls_lo']:+6.2f},{row['ls_hi']:+6.2f}] | "
              f"official {row['off_measured']:+6.2f}% [{row['off_lo']:+6.2f},{row['off_hi']:+6.2f}]", flush=True)
    return table


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--dataset", required=True, choices=list(RUNS))
    pa.add_argument("--workers", type=int, default=8)
    pa.add_argument("--limit", type=int, default=None)
    a = pa.parse_args()
    from multiprocessing import Pool
    from pathlib import Path
    from methods.common import new_run, write_json

    rgb = {int(r["index"]): r["rgb"] for r in csv.DictReader(open(f"{RUNS[a.dataset][0]}/metrics.csv"))}
    idx = sorted(rgb)
    if a.dataset == "diode":
        keep = {int(x) for x in Path(f"{BASE}/data/test/diode_rest671.txt").read_text().split()}
        idx = [i for i in idx if i in keep]
    idx = idx[: a.limit]
    run = new_run(f"ensemble_gain_{a.dataset}", {
        "script": "methods/analysis/ensemble/ensemble_gain.py", "dataset": a.dataset, "n": len(idx), "indices": idx,
        "source_runs": RUNS[a.dataset], "sets": SETS[a.dataset], "inference": "none (saved predictions)",
        "official_alignment": "ppd_ransac_log", "bootstrap": "paired, images, 5000, seed 2025"})
    print(f"RUN_DIR={run}", flush=True)
    rows = []
    with Pool(a.workers, init, (a.dataset,)) as pool:
        for n, out in enumerate(pool.imap(work, [(i, rgb[i]) for i in idx], chunksize=4)):
            rows += out
            if (n + 1) % 50 == 0:
                print(f"[{n + 1}/{len(idx)}]", flush=True)
    with open(run / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    summarize(rows, run / "summary.csv")
    write_json(run / "status.json", {"status": "complete", "n_images": len(idx), "rows": len(rows)})


if __name__ == "__main__":
    main()
