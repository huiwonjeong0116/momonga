"""Dispatch the public commands without importing PyTorch for CPU-only work."""

import argparse
import runpy
import sys

from .common import UPSTREAM

COMMANDS = {
    "evaluate": ("scripts.evaluate", "Rebuild the main tables from recorded scores and timings (CPU)"),
    "adaptive": ("methods.analysis.adaptive.replay", "Check whether disagreement predicts the benefit of more views (CPU)"),
    "check": ("tools.check_contamination", "Check split membership and input checksums (CPU)"),
    "setup": ("tools.prepare_upstream", "Restore and verify the bundled Marigold V2 source"),
    "rescore": (
        "scripts.rescore",
        "Score archived predictions against ground truth (CPU, external data required)",
    ),
    "infer": ("scripts.infer", "Run the official baseline and variability experiments (GPU for inference)"),
}


def main():
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="Marigold V2. Start with python main.py evaluate.",
        epilog="Run python main.py <command> --help for options.",
    )
    sub = parser.add_subparsers(dest="command", title="Commands")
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
        and not (command == "infer" and args[0] == "download-models")
        and not {"-h", "--help"}.intersection(args)
    ):
        if not (UPSTREAM / ".git").exists():
            parser.error(
                "Run python main.py setup first. See docs/reproduction.md for installation instructions."
            )
    # Leave argument parsing and failure logging to the original command.
    original = sys.argv
    sys.argv = [f"python main.py {command}", *args]
    try:
        runpy.run_module(COMMANDS[command][0], run_name="__main__")
    except ModuleNotFoundError as exc:
        if exc.name == "numpy":
            parser.error(
                "Install NumPy with python -m pip install -r requirements.txt"
            )
        raise
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    finally:
        sys.argv = original
