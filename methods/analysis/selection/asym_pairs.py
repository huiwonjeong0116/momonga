"""Offline analysis for folder 15: pairs of one full-size Stage-2 pass and a smaller Stage-1 flipped pass.

Reads the two selection-set runs made by folder 15's run.sh (results/runs/hwjeong/explore9_{nyuv2_train,diode_dev}_*,
the latest of each that holds folder 15's conditions) and reuses the per-pair analysis of folder 08 (variant_diversity.py): solo quality, error
correlation, predicted and measured pair gain with group bootstrap. Adds the time of each condition relative to
the first member (mean t_total from the run's metrics.csv; shared GPU, relative only).

Usage: python -m methods.analysis.selection.asym_pairs [--workers 16]
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import methods.analysis.ensemble.variant_diversity as vd  # noqa: E402

R = f"{vd.BASE}/results/runs/hwjeong"


def run_with(pattern, key):
    """Latest run under R whose saved predictions hold the condition `key` (other folders write explore9 runs too)."""
    import numpy as np

    first = {r: sorted(glob.glob(f"{r}/predictions/*.npz"))[:1] for r in sorted(glob.glob(f"{R}/{pattern}"))}
    return [r for r, f in first.items() if f and key in np.load(f[0]).files][-1:]


vd.SOURCES = {"nyuv2": ("res768", "train", run_with("explore9_nyuv2_train_*", "res448_c.rp170.s1.f")),
              "diode": ("res1024", "test", run_with("explore9_diode_dev_*", "res512_c.s1.f"))}

if __name__ == "__main__":
    import numpy as np

    for d, (base, _, runs) in vd.SOURCES.items():
        t = {}
        for r in csv.DictReader(open(f"{runs[0]}/metrics.csv")):
            t.setdefault(r["condition"], []).append(float(r["t_total"]))
        print(f"{d} time vs one {base} pass ({os.path.basename(runs[0])}): " + ", ".join(
            f"{k} {np.mean(v) / np.mean(t[base]) * 100:.0f}%" for k, v in t.items()), flush=True)
    vd.main()
