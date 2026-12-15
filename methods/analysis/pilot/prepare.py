"""Verify downloaded pinned models and extract the official NYUv2 archive."""

import json
import tarfile

from methods.common import (
    ROOT,
    assets_dir,
    data_dir,
    sha256,
    write_json,
    require_data,
    audit_data,
    split_rows,
)
from methods.runtime import index_assets


def main():
    archive = data_dir() / "nyuv2/nyu_labeled_extracted.tar"
    if archive.with_suffix(".tar.aria2").exists():
        raise RuntimeError("NYUv2 archive download is still in progress")
    files = json.loads((ROOT / "manifests/model_files.json").read_text())
    locations = {
        "Qwen/Qwen-Image-Edit-2509": "Qwen-Image-Edit-2509",
        "huawei-bayerlab/marigold-v2-0": "Marigold-V2",
    }
    for row in files:
        path = assets_dir() / "checkpoints" / locations[row["repo_id"]] / row["path"]
        if not path.is_file() or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"Incomplete model file: {path}")
    index_assets()
    indexed = {
        r["path"]: r
        for r in json.loads((ROOT / "manifests/assets.json").read_text())["files"]
    }
    for row in files:
        if row["sha256"]:
            rel = f"checkpoints/{locations[row['repo_id']]}/{row['path']}"
            if indexed[rel]["sha256"] != row["sha256"]:
                raise RuntimeError(f"Model hash mismatch: {rel}")
    print("Official model sizes and LFS SHA-256 verified", flush=True)
    with tarfile.open(archive) as tar:
        members = {m.name.removeprefix("./") for m in tar.getmembers() if m.isfile()}
        expected = {s for row in split_rows("nyuv2") for s in row if s != "None"}
        if not expected.issubset(members):
            raise RuntimeError(
                f"Incomplete NYUv2 archive: {len(expected - members)} required files missing"
            )
        tar.extractall(archive.parent, filter="data")
    write_json(
        ROOT / "manifests/download_nyuv2.json",
        {
            "dataset": "nyuv2",
            "url": "https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/nyuv2/nyu_labeled_extracted.tar",
            "transport": "aria2, 8 connections, same official archive",
            "sha256": sha256(archive),
            "bytes": archive.stat().st_size,
        },
    )
    write_json(ROOT / "manifests/data_audit.json", audit_data())
    require_data(["nyuv2"])
    print("NYUv2: all 654 split entries available", flush=True)


if __name__ == "__main__":
    main()
