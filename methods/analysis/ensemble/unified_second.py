"""Offline analysis for folder 23: second-member candidates with RoPE scaling on the selection sets.

Applies the per-pair analysis of folder 15 (variant_diversity.py) and the merge-weight analysis of folder 22
(asym_fusion.py) to a folder-23 run: results/runs/hwjeong/explore9_diode_dev_* (the latest holding
res640_c.rp130.s1.f) or, with --dataset nyuv2, explore9_nyuv2_train_* (the latest holding res640_c.rp120.s1.f).

Usage: python -m methods.analysis.ensemble.unified_second [--dataset diode|nyuv2] [--workers 16]
"""

from __future__ import annotations

import sys

import methods.analysis.selection.asym_fusion as af
import methods.analysis.ensemble.variant_diversity as vd
from methods.analysis.selection.asym_pairs import run_with

if __name__ == "__main__":
    dataset = "diode"
    if "--dataset" in sys.argv:
        k = sys.argv.index("--dataset")
        dataset = sys.argv[k + 1]
        del sys.argv[k:k + 2]
    vd.SOURCES.clear()  # the dict asym_fusion holds too
    if dataset == "diode":
        vd.SOURCES["diode"] = ("res1024", "test", run_with("explore9_diode_dev_*", "res640_c.rp130.s1.f"))
    else:
        vd.SOURCES["nyuv2"] = ("res768", "train", run_with("explore9_nyuv2_train_*", "res640_c.rp120.s1.f"))
    assert af.SOURCES is vd.SOURCES
    vd.main()
    af.main()
