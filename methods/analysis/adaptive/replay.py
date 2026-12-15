"""Measure how well two-view disagreement ranks error and the gain from additional views."""

import argparse
import csv
from datetime import datetime, timezone
import json
import platform
from pathlib import Path

import numpy as np

from methods.analysis.replay import check, images, splits
from methods.common import ROOT, read_config, sha256, write_csv, write_json

STUDY = ROOT / "results/studies/adaptive"


def ranks(x):
    """Assign the average rank to tied values."""
    _, indices, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[indices.reshape(-1)]


def correlations(path, expected):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(len(rows) == len(expected) and {int(r["i"]) for r in rows} == set(expected),
          f"Image IDs do not match the split in {path}")
    u, two, four, six = np.array([
        [float(r[k]) for k in ("d2_u", "absrel_2", "absrel_4", "absrel_6")]
        for r in rows
    ]).T
    features = [ranks(v) for v in (u, two, two - four, two - six)]
    check(all(np.isfinite(v).all() for v in (u, two, four, six)), f"Nonfinite values in {path}")
    check(all(np.ptp(v) > 0 for v in features), f"Constant feature or outcome in {path}")
    error, gain4, gain6 = np.corrcoef(features)[0, 1:]
    return dict(images=len(rows), rho_error=float(error), rho_gain4=float(gain4), rho_gain6=float(gain6))


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    test = splits()
    groups = {
        "nyu_train": images(ROOT / "data/dev/nyuv2.csv", 100),
        "nyu_train795": range(795),
        "nyu_test": test["nyuv2"],
        "diode_rest": test["diode"],
    }
    inputs = [ROOT / "manifests/source_map.json", *sorted((ROOT / "data").glob("*/*.csv")),
              *sorted((ROOT / "data").glob("*/*.txt"))]
    manifest = json.loads(inputs[0].read_text())
    rows = []
    for split, ids in groups.items():
        path = STUDY / f"table_{split}.csv"
        expected = manifest["copies"][str(path.relative_to(ROOT))]["sha256"]
        check(sha256(path) == expected, f"Study table has changed: {path}")
        inputs.append(path)
        rows.append({"split": split, **correlations(path, ids)})
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = ROOT / "results/runs" / f"adaptive_{stamp}"
    out.mkdir(parents=True)
    write_csv(out / "correlations.csv", rows)
    write_json(out / "run.json", {
        "command": ["python", "main.py", "adaptive"],
        "adaptive_commit": manifest["adaptive_commit"],
        "upstream_commit": read_config()["upstream_commit"],
        "settings": {"feature": "d2_u", "targets": ["AbsRel2", "AbsRel2 - AbsRel4", "AbsRel2 - AbsRel6"],
                     "statistic": "Spearman with average ranks for ties"},
        "seed": None, "inference": "none", "model": "none, deterministic table analysis",
        "python": platform.python_version(), "numpy": np.__version__,
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in inputs},
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
                          [Path(__file__).resolve(), ROOT / "methods/analysis/replay.py", ROOT / "methods/common.py"]},
    })
    print("Split             Images    Error    Gain 2→4    Gain 2→6")
    for r in rows:
        print(f"{r['split']:16} {r['images']:7} {r['rho_error']:8.4f} {r['rho_gain4']:11.4f} {r['rho_gain6']:11.4f}")
    print("Spearman correlations saved to", out / "correlations.csv")


if __name__ == "__main__":
    main()
