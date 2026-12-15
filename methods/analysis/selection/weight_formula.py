"""Folder 24 (CPU, reads CSVs only): merge weight from the covariance model vs the best weight on the grid.

  w* = (1 - rho q) / (1 + q^2 - 2 rho q)
q = mean solo AbsRel of the second member / mean AbsRel of the first (least squares), rho = median per-image
correlation of their log errors; both from a variant_diversity run (folder 15). The measured side is an
asym_fusion run on the same predictions: the sigma-0 cell with the lowest mean AbsRel per domain.

Usage: python -m methods.analysis.selection.weight_formula VARIANT_DIVERSITY_RUN ASYM_FUSION_RUN
"""

from __future__ import annotations

import csv
import sys


def main():
    vd_run, af_run = sys.argv[1:3]
    model = {(r["domain"], r["variant"]): (1 + float(r["quality_ls"]) / 100, float(r["rho_median"]))
             for r in csv.DictReader(open(f"{vd_run}/summary.csv"))}
    cells = {}
    for r in csv.DictReader(open(f"{af_run}/summary.csv")):
        if r["cell"] != "cv" and r["cell"].endswith("_s0"):
            cells.setdefault((r["domain"], r["variant"]), {})[float(r["cell"][1:].split("_")[0])] = float(r["ls"])
    grid = sorted(next(iter(cells.values())))
    hits = 0
    print("domain variant | q | rho | w* (clipped to grid range) | best grid w | LS at best / at 0.3 / at 0.5 | match (|diff| <= 0.1)")
    for (dom, v), (q, rho) in model.items():
        w = (1 - rho * q) / (1 + q * q - 2 * rho * q)
        wc = min(max(w, grid[0]), grid[-1])
        c = cells[dom, v]
        best = min(c, key=c.get)
        ok = abs(best - wc) <= 0.1 + 1e-9
        hits += ok and dom != "diode_indoor"
        print(f"  {dom:13s} {v:22s} | {q:.3f} | {rho:.3f} | {w:+.2f} ({wc:.2f}) | {best:.2f} | "
              f"{c[best]:+.2f}% / {c[0.3]:+.2f}% / {c[0.5]:+.2f}% | {'yes' if ok else 'NO'}")
    n = sum(d != "diode_indoor" for d, _ in model)
    print(f"\nmatches outside diode_indoor: {hits}/{n}")


if __name__ == "__main__":
    main()
