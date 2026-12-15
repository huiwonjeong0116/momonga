"""저장된 이미지별 점수와 시간으로 최종 결과를 다시 계산합니다."""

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
        help="기본값 configs/evaluation.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="비어 있는 출력 경로. 기본값 results/runs/evaluate_<UTC>",
    )
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = args.out or ROOT / "results/runs" / f"evaluate_{stamp}"
    print(f"CPU 재집계 · {out}", flush=True)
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
                f"기준 결과와 차이가 있습니다. {out}의 summary.csv와 eval_results.json을 확인하세요."
            )
        print("\n기준 결과 일치 · 비교표 36행, 평균 시간, 시간 비율과 95% 신뢰구간")
    print("상세 표", out / "summary.csv")


if __name__ == "__main__":
    main()
