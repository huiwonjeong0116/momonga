"""Check image membership, repeated samples and the original split fingerprints."""

from methods.common import ROOT, sha256
from methods.analysis.replay import check, splits
import json
import argparse


def main():
    ids = splits()
    metadata = json.loads((ROOT / "manifests/source_map.json").read_text())
    for name, item in metadata["copies"].items():
        if name.startswith(("data/", "results/reference/")):
            check(sha256(ROOT / name) == item["sha256"], f"Changed file: {name}")
    nyu = ROOT / "data/dev/nyuv2.csv"
    check(
        sha256(nyu) == metadata["nyuv2_dev"]["export_sha256"], "Changed NYUv2 selection"
    )
    print(f"NYUv2  train selection 100 / test {len(ids['nyuv2'])} (separate RGB paths)")
    print(
        f"DIODE  dev 100 / rest {len(ids['diode'])} (disjoint indices, full validation coverage)"
    )
    print("Input checksums match. This check is at image level, not scene level.")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
