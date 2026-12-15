"""Recompute the final results from stored per-image scores and inference times."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from methods.common import ROOT
from methods.analysis.replay import DEFAULT_CONFIG, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Default file is configs/evaluation.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="New or empty directory. Defaults to results/runs/evaluate_<UTC>.",
    )
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = args.out or ROOT / "results/runs" / f"evaluate_{stamp}"
    print(f"CPU evaluation · {out}", flush=True)
    result = evaluate(args.config, out)
    print("\nDataset   Method         AbsRel (%)   δ1 (%)   Time (ms)")
    for dataset, values in result["accuracy"].items():
        for condition in ("official", "single", "pair"):
            method = condition if condition == "official" else "fast " + condition
            m = values[method]
            t = result["latency"][dataset]["mean_seconds"][condition]
            print(
                f"{dataset:9} {method:13} {m['absrel_pct']:10.3f} {m['delta1_pct']:8.2f} {t * 1000:11.1f}"
            )
    if result.get("reference_match") is not None:
        if not result["reference_match"]:
            raise SystemExit(
                f"Results differ from the reference. Inspect summary.csv and eval_results.json in {out}."
            )
        print("\nReference matched for all 36 rows, mean times, time ratios and 95% intervals.")
    print("Full table", out / "summary.csv")


if __name__ == "__main__":
    main()
