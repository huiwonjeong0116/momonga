"""Check the predictions P1-P4 of folder 06 against ensemble_gain summary.csv files (no GPU).

Usage: python -m methods.analysis.ensemble.ensemble_gain_check SUMMARY.csv [SUMMARY.csv ...]
"""

import csv
import sys

import numpy as np


def spearman(a, b):
    rank = lambda v: np.argsort(np.argsort(v))
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


rows = [r for f in sys.argv[1:] for r in csv.DictReader(open(f))]
v = lambda rs, k: np.array([float(r[k]) for r in rs])
dom = lambda d: [r for r in rows if r["domain"] == d]
get = lambda d, s, k: float(next(r[k] for r in rows if r["domain"] == d and r["set"] == s))
domains = list(dict.fromkeys(r["domain"] for r in rows))

print(f"points: {len(rows)} (domain x ensemble)")
for model in ("cov", "rho"):
    gap = np.abs(v(rows, f"pred_{model}") - v(rows, "ls_measured"))
    print(f"P1 {model}: LS scoring, Spearman {spearman(v(rows, f'pred_{model}'), v(rows, 'ls_measured')):.3f}, "
          f"median |gap| {np.median(gap):.2f} pp, max {gap.max():.2f} pp")
for d in domains:
    gap = np.abs(v(dom(d), "pred_cov") - v(dom(d), "off_measured"))
    gap_ls = np.abs(v(dom(d), "pred_cov") - v(dom(d), "ls_measured"))
    print(f"P2 {d:13s}: official scoring median |gap| {np.median(gap):.2f} pp (max {gap.max():.2f}); "
          f"LS scoring {np.median(gap_ls):.2f} pp (max {gap_ls.max():.2f})")
for d in domains:
    print(f"P3 {d:13s}: rho flip {get(d, 'flip', 'rho_median'):.3f} | pad16 {get(d, 'pad16', 'rho_median'):.3f} "
          f"ar112 {get(d, 'ar112', 'rho_median'):.3f} rope {get(d, 'rope', 'rho_median'):.3f} "
          f"res896 {get(d, 'res896', 'rho_median'):.3f} stage1 {get(d, 'stage1', 'rho_median'):.3f}")
d = "diode_indoor"
print(f"P4 {d} stage1: rho model {get(d, 'stage1', 'pred_rho'):+.2f}%, cov model {get(d, 'stage1', 'pred_cov'):+.2f}%, "
      f"measured LS {get(d, 'stage1', 'ls_measured'):+.2f}%, official {get(d, 'stage1', 'off_measured'):+.2f}%")
for d in domains:
    rho = get(d, "flip", "rho_median")
    print(f"ceiling {d:13s}: flip-type members, K -> infinity: {(np.sqrt(rho) - 1) * 100:+.2f}% (rho model)")
