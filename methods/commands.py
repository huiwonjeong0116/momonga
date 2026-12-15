"""Dispatch the public commands without importing PyTorch for CPU-only work."""

import argparse
import runpy
import sys

from .common import UPSTREAM

COMMANDS = {
    "evaluate": ("scripts.evaluate", "저장된 점수로 최종 표 재집계 (CPU)"),
    "check": ("tools.check_contamination", "이미지 분할과 입력 파일 검사 (CPU)"),
    "setup": ("tools.prepare_upstream", "포함된 Marigold V2 공식 소스 복원 및 검증"),
    "rescore": (
        "scripts.rescore",
        "기존 NPZ와 정답으로 다시 채점 (CPU, 원본 자료 필요)",
    ),
    "infer": ("scripts.infer", "공식 추론과 변동성 실험 (모델 실행은 GPU 필요)"),
}


def main():
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="Marigold V2 · 처음 실행할 때는 python main.py evaluate 를 사용하세요.",
        epilog="세부 옵션은 python main.py <명령> --help 로 확인하세요.",
    )
    sub = parser.add_subparsers(dest="command", title="실행 명령")
    for name, (_, description) in COMMANDS.items():
        sub.add_parser(name, help=description, add_help=False)
    if len(sys.argv) == 1:
        parser.print_help()
        return
    command = parser.parse_args(sys.argv[1:2]).command
    args = sys.argv[2:]
    if (
        command in ("rescore", "infer")
        and args
        and not {"-h", "--help"}.intersection(args)
    ):
        if not (UPSTREAM / ".git").exists():
            parser.error(
                "먼저 python main.py setup 을 실행하세요. 환경 설정은 docs/reproduction.md를 참고하세요."
            )
    # Leave argument parsing and failure logging to the original command.
    original = sys.argv
    sys.argv = [f"python main.py {command}", *args]
    try:
        runpy.run_module(COMMANDS[command][0], run_name="__main__")
    except ModuleNotFoundError as exc:
        if exc.name == "numpy":
            parser.error(
                "NumPy가 필요합니다. python -m pip install -r requirements.txt"
            )
        raise
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    finally:
        sys.argv = original
