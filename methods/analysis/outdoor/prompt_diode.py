"""Offline analysis for folder 17: prompt variants on the DIODE selection set, analysed like folder 08.

Reads the latest results/runs/hwjeong/explore_diode_dev_* run and reuses variant_diversity.py (solo quality, error
correlation, predicted and measured pair gain with group bootstrap).

Usage: python -m methods.analysis.outdoor.prompt_diode [--workers 16]
"""

from __future__ import annotations

import glob

import methods.analysis.ensemble.variant_diversity as vd

vd.SOURCES = {"diode": ("res1024", "test", sorted(glob.glob(f"{vd.BASE}/results/runs/hwjeong/explore_diode_dev_*"))[-1:])}

if __name__ == "__main__":
    vd.main()
