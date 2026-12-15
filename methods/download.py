"""Download the official evaluation archives and pinned pretrained models."""

import json
import subprocess
import tarfile

from .common import ROOT, assets_dir, data_dir, sha256, write_json

BASE = "https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/"
ARCHIVES = {
    "diode": "diode_val.tar",
    "eth3d": "eth3d.tar",
    "nyuv2": "nyu_labeled_extracted.tar",
}
BLOCKED = {
    "scannet": "ScanNet requires signed terms and an institutional email. Downloads are disabled. See docs/dataset_access.md.",
    "kitti": "The KITTI provider requires login. Downloads are disabled pending a review of mirror terms. See docs/dataset_access.md.",
}


def download_data(dataset, execute=False):
    if dataset in BLOCKED:
        raise RuntimeError(BLOCKED[dataset])
    url = BASE + dataset + "/" + ARCHIVES[dataset]
    target = data_dir() / dataset
    plan = {
        "dataset": dataset,
        "url": url,
        "destination": str(target),
        "execute": execute,
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if not execute:
        return
    target.mkdir(parents=True, exist_ok=True)
    archive = target / ARCHIVES[dataset]
    # wget stops on 401/403; no login, cookies or license acceptance is attempted.
    subprocess.run(
        [
            "wget",
            "--continue",
            "--max-redirect=0",
            "--timeout=60",
            "--tries=2",
            "--output-document",
            str(archive),
            url,
        ],
        check=True,
    )
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    write_json(
        ROOT / "manifests" / f"download_{dataset}.json",
        {**plan, "sha256": sha256(archive), "bytes": archive.stat().st_size},
    )


MODEL_DIRS = {
    "Qwen/Qwen-Image-Edit-2509": "Qwen-Image-Edit-2509",
    "huawei-bayerlab/marigold-v2-0": "Marigold-V2",
}


def model_plan():
    """Use the same pinned file list for the preview, download and offline check."""
    sources = json.loads((ROOT / "manifests/model_sources.json").read_text())
    files = json.loads((ROOT / "manifests/model_files.json").read_text())
    plan = []
    for source in sources:
        repo = source["repo_id"]
        rows = [r for r in files if r["repo_id"] == repo]
        if not rows or any(r["revision"] != source["revision"] for r in rows):
            raise ValueError(f"Missing files or inconsistent revisions for {repo}")
        directory = assets_dir() / "checkpoints" / MODEL_DIRS[repo]
        plan.append((source, directory, rows))
    if sum(len(rows) for _, _, rows in plan) != len(files):
        raise ValueError("Unknown repository in manifests/model_files.json")
    return plan


def verify_file(path, row):
    if not path.is_file():
        raise FileNotFoundError(f"Missing model file: {path}")
    if path.stat().st_size != row["bytes"] or sha256(path) != row["sha256"]:
        raise ValueError(f"Model size or SHA-256 mismatch: {path}")


def download_models(execute=False, *, verify_only=False):
    if execute and verify_only:
        raise ValueError("Cannot download in offline verification mode")
    plan = model_plan()
    total = sum(row["bytes"] for _, _, rows in plan for row in rows)
    count = sum(len(rows) for _, _, rows in plan)
    print(f"Pinned model files: {count} ({total / 1e9:.2f} GB)")
    if not execute and not verify_only:
        for source, directory, rows in plan:
            print(f"{source['repo_id']} @ {source['revision']} -> {directory}")
            for row in rows:
                print(" ", row["path"])
        print("Preview only. Use --execute to download or --verify-only to check local files.")
        return

    # Never overwrite an existing checkpoint that differs from the pinned file.
    missing = []
    for source, directory, rows in plan:
        pending = []
        for row in rows:
            path = directory / row["path"]
            if execute and not path.exists() and not path.is_symlink():
                pending.append(row)
            else:
                verify_file(path, row)
        if pending:
            missing.append((source, directory, pending))

    if missing:
        try:
            from huggingface_hub import HfApi, snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "Install huggingface_hub==1.8.0 to download the pretrained weights"
            ) from exc

        api = HfApi(token=False)
        for source, _, _ in missing:
            info = api.model_info(source["repo_id"], revision=source["revision"])
            if info.gated or info.private or info.sha != source["revision"]:
                raise RuntimeError(f"Public pinned revision unavailable: {source['repo_id']}")
        for source, directory, rows in missing:
            snapshot_download(
                repo_id=source["repo_id"],
                revision=source["revision"],
                token=False,
                local_dir=str(directory),
                allow_patterns=[row["path"] for row in rows],
            )
            for row in rows:
                verify_file(directory / row["path"], row)
    print(f"Verified sizes and SHA-256 hashes of all {count} model files.")
