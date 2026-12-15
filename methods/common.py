"""Paths, immutable inputs and run provenance; usable without ML dependencies."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/marigold-v2"
CONFIG = ROOT / "configs/experiment.json"
SPLITS = {
    "diode": ("diode_depth/diode_val_all_filename_list.txt", 771),
    "eth3d": ("eth3d_depth/eth3d_filename_list.txt", 454),
    "kitti": ("kitti_depth/eigen_test_files_with_gt.txt", 697),
    "nyuv2": ("nyu_depth/labeled/filename_list_test.txt", 654),
    "scannet": ("scannet_depth/scannet_val_sampled_list_800_1.txt", 800),
}


def read_config():
    return json.loads(CONFIG.read_text())


def assets_dir():
    return Path(os.environ.get("DEPTH_ASSETS_DIR", ROOT / "assets")).resolve()


def data_dir():
    return Path(
        os.environ.get(
            "MARIGOLD_DEPTH_EVAL_DATASET_ROOT",
            assets_dir() / "datasets/marigold_depth_eval",
        )
    ).resolve()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(UPSTREAM), *args], text=True
    ).strip()


def assert_upstream():
    actual = git("rev-parse", "HEAD")
    if actual != read_config()["upstream_commit"]:
        raise RuntimeError(f"Upstream commit mismatch: {actual}")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Official tracked files have changed; stop.")
    return actual


def split_path(dataset):
    return UPSTREAM / "evaluation/data_split" / SPLITS[dataset][0]


def split_rows(dataset):
    rows = [
        s.split() for s in split_path(dataset).read_text().splitlines() if s.strip()
    ]
    if len(rows) != SPLITS[dataset][1]:
        raise RuntimeError(f"Unexpected split size for {dataset}: {len(rows)}")
    if len({r[0] for r in rows}) != len(rows):
        raise RuntimeError(f"Duplicate RGB paths in {dataset}")
    return rows


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def write_csv(path, rows, fields=None):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def provenance(settings):
    tracked = [
        CONFIG,
        ROOT / "main.py",
        ROOT / "pyproject.toml",
        *sorted((ROOT / "scripts").glob("*.py")),
        *sorted((ROOT / "methods").rglob("*.py")),
    ]
    if (ROOT / "manifests/model_sources.json").exists():
        tracked.append(ROOT / "manifests/model_sources.json")
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.orig_argv,
        "cwd": os.getcwd(),
        "python": sys.version,
        "upstream_commit": assert_upstream(),
        "settings": settings,
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in tracked},
        "split_sha256": {ds: sha256(split_path(ds)) for ds in SPLITS},
        "assets_manifest_sha256": sha256(ROOT / "manifests/assets.json")
        if (ROOT / "manifests/assets.json").exists()
        else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "packages": {
            d.metadata["Name"]: d.version
            for d in importlib.metadata.distributions()
            if d.metadata["Name"]
        },
    }


def runs_dir():
    owner = os.environ.get("MARIGOLD_RUN_OWNER", "")
    if owner and (not owner.isidentifier() or owner.startswith("_")):
        raise ValueError("MARIGOLD_RUN_OWNER must be a simple user name")
    return ROOT / "results/runs" / owner


def new_run(kind, settings):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = runs_dir() / f"{kind}_{stamp}"
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / "run.json", provenance(settings))
    write_json(path / "environment.json", runtime_environment())
    for source in sorted((ROOT / "methods").rglob("*.py")):
        target = path / "source" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    shutil.copyfile(CONFIG, path / "experiment.json")
    for name in ("assets.json", "model_sources.json"):
        source = ROOT / "manifests" / name
        if source.exists():
            shutil.copyfile(source, path / name)
    write_json(path / "status.json", {"status": "started"})
    return path


def runtime_environment():
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch

        info.update(
            torch=torch.__version__,
            cuda_build=torch.version.cuda,
            cuda_available=torch.cuda.is_available(),
            cudnn_version=torch.backends.cudnn.version(),
            gpu_names=[
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ],
        )
    except ImportError:
        info["torch"] = "not installed"
    return info


def audit_data(datasets=None):
    results = []
    for ds in datasets or SPLITS:
        rows = split_rows(ds)
        missing = []
        present = 0
        for index, row in enumerate(rows):
            absent = [
                s for s in row if s != "None" and not (data_dir() / ds / s).is_file()
            ]
            if absent:
                missing.append({"index": index, "paths": absent})
            else:
                present += 1
        results.append(
            {
                "dataset": ds,
                "expected": len(rows),
                "present": present,
                "status": "complete" if not missing else "missing",
                "missing": missing,
            }
        )
    return results


def require_data(datasets):
    report = audit_data(datasets)
    bad = [r for r in report if r["status"] != "complete"]
    if bad:
        raise RuntimeError(
            "Incomplete datasets (silent subset evaluation is forbidden): "
            + ", ".join(f"{r['dataset']} {r['present']}/{r['expected']}" for r in bad)
        )


def select_indices(dataset, count=50):
    salt = read_config()["selection_salt"]
    rows = split_rows(dataset)
    if not 1 <= count <= len(rows):
        raise ValueError("Invalid selection size")
    ranked = sorted(
        range(len(rows)),
        key=lambda i: hashlib.sha256(
            f"{salt}:{dataset}:{i}:{rows[i][0]}".encode()
        ).hexdigest(),
    )
    return ranked[:count]
