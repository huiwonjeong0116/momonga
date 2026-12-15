"""Restore a clean, pinned Marigold V2 checkout from the included Git bundle."""

import argparse
from pathlib import Path
import subprocess
import tempfile

from methods.common import UPSTREAM, assert_upstream, read_config, sha256

BUNDLE = UPSTREAM.parent / "marigold-v2.bundle"


def check_bundle():
    expected = BUNDLE.with_suffix(".bundle.sha256").read_text().split()[0]
    if sha256(BUNDLE) != expected:
        raise RuntimeError(
            "Marigold V2 bundle SHA-256 mismatch. Restore the original bundle."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        help="Optional local Git repository or official URL instead of the bundle",
    )
    args = parser.parse_args()
    if not UPSTREAM.exists():
        if not args.source:
            check_bundle()
        commit = read_config()["upstream_commit"]
        # Publish only after checkout succeeds. Never overwrite an existing repository.
        with tempfile.TemporaryDirectory(dir=UPSTREAM.parent) as tmp:
            repo = Path(tmp) / "repo"
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--quiet",
                    "--no-hardlinks",
                    "--no-checkout",
                    "--",
                    args.source or str(BUNDLE),
                    str(repo),
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(repo), "checkout", "--quiet", "--detach", commit],
                check=True,
            )
            repo.rename(UPSTREAM)
    if not (UPSTREAM / ".git").exists():
        raise RuntimeError(f"Expected a Git checkout in {UPSTREAM}")
    print("Verified Marigold V2", assert_upstream())
    print(UPSTREAM)


if __name__ == "__main__":
    main()
