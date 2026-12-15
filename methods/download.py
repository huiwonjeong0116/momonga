"""Only the depth evaluation archives linked in the official README."""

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


def download_models(execute=False):
    sources = json.loads((ROOT / "manifests/model_sources.json").read_text())
    specs = {
        "Qwen/Qwen-Image-Edit-2509": (
            "Qwen-Image-Edit-2509",
            ["transformer/*", "vae/*", "model_index.json"],
        ),
        "huawei-bayerlab/marigold-v2-0": (
            "Marigold-V2",
            ["depth/Log-stage2/*", "qwen_text_embeddings/*"],
        ),
    }
    for source in sources:
        name, patterns = specs[source["repo_id"]]
        print(
            json.dumps(
                {
                    **source,
                    "destination": str(assets_dir() / "checkpoints" / name),
                    "allow_patterns": patterns,
                    "execute": execute,
                },
                indent=2,
            )
        )
    if not execute:
        return
    from huggingface_hub import HfApi, snapshot_download

    for source in sources:
        info = HfApi(token=False).model_info(
            source["repo_id"], revision=source["revision"]
        )
        if info.gated or info.private:
            raise RuntimeError(
                "Repository now requires authorization; stop without login"
            )
        name, patterns = specs[source["repo_id"]]
        snapshot_download(
            repo_id=source["repo_id"],
            revision=source["revision"],
            token=False,
            local_dir=str(assets_dir() / "checkpoints" / name),
            allow_patterns=patterns,
        )
