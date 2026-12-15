"""공식 모델 실행 · 예시 python main.py infer baseline --datasets nyuv2"""

import argparse
import json
import os
from pathlib import Path

from .common import ROOT, SPLITS, assets_dir, audit_data, write_json


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("DEPTH_ASSETS_DIR", str(assets_dir()))
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor", help="환경과 데이터 준비 상태 확인")
    sub.add_parser("select", help="고정 이미지 50장과 온도 실험 20장 선택")
    sub.add_parser("audit-data", help="공식 이미지 목록과 실제 파일 대조")
    sub.add_parser("index-assets", help="모델 파일 해시 기록")
    download = sub.add_parser(
        "download-data",
        help="데이터 다운로드 계획 확인. 실행하려면 --execute 지정",
    )
    download.add_argument("dataset", choices=list(SPLITS))
    download.add_argument("--execute", action="store_true")
    models = sub.add_parser(
        "download-models",
        help="공개 모델 다운로드 계획 확인. 실행하려면 --execute 지정",
    )
    models.add_argument("--execute", action="store_true")
    descriptions = {
        "baseline": "공식 베이스라인 실행",
        "randomness": "seed와 인코딩 모드별 예측 비교",
        "variability": "고정 이미지와 seed로 변동성 측정",
    }
    for name in descriptions:
        cmd = sub.add_parser(name, help=descriptions[name])
        cmd.add_argument(
            "--datasets", nargs="+", choices=list(SPLITS), default=list(SPLITS)
        )
    parity = sub.add_parser("verify-parity", help="공식 추론과 sample/T=1 인코더 대조")
    parity.add_argument("baseline_run", type=Path)
    collect = sub.add_parser(
        "compare-paper",
        help="configs/paper_reference.csv에 직접 입력한 논문값과 비교",
    )
    collect.add_argument("baseline_run", type=Path)
    args = parser.parse_args()
    if args.action == "doctor":
        from .runtime import doctor

        result = doctor(ROOT / "manifests/environment.json")
        print(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k not in ("packages", "source_sha256")
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.action == "select":
        from .experiments import save_selection

        save_selection()
        print(ROOT / "manifests/selection.json")
    elif args.action == "audit-data":
        report = audit_data()
        write_json(ROOT / "manifests/data_audit.json", report)
        print(
            json.dumps(
                [{k: v for k, v in r.items() if k != "missing"} for r in report],
                indent=2,
            )
        )
    elif args.action == "download-data":
        from .download import download_data

        download_data(args.dataset, args.execute)
    elif args.action == "download-models":
        from .download import download_models

        download_models(args.execute)
    elif args.action == "index-assets":
        from .runtime import index_assets

        index_assets()
    elif args.action == "baseline":
        from .runtime import run_baseline

        print(run_baseline(args.datasets))
    elif args.action == "verify-parity":
        from .runtime import run_parity

        print(run_parity(args.baseline_run))
    elif args.action == "compare-paper":
        from .runtime import collect_baseline

        run = args.baseline_run.resolve()
        status = json.loads((run / "status.json").read_text())
        if status["status"] != "complete":
            raise RuntimeError("Baseline is not complete")
        settings = json.loads((run / "run.json").read_text())["settings"]
        print(collect_baseline(status["official_run"], run, settings["datasets"]))
    elif args.action == "randomness":
        from .experiments import run_randomness

        print(run_randomness(args.datasets))
    elif args.action == "variability":
        from .experiments import run_variability

        print(run_variability(args.datasets))


if __name__ == "__main__":
    # Preserve failures even when a subprocess fails before a summary is written.
    import traceback

    existing = set((ROOT / "results/runs").glob("*/status.json"))
    try:
        main()
    except BaseException as exc:
        for path in set((ROOT / "results/runs").glob("*/status.json")) - existing:
            status = json.loads(path.read_text())
            if status.get("status") == "started":
                write_json(path, {"status": "failed", "error": repr(exc)})
                (path.parent / "exception.txt").write_text(traceback.format_exc())
        raise
