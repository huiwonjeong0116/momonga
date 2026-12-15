"""Run official launchers unchanged, validate completeness, record exact assets."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import time

from .common import (
    ROOT,
    UPSTREAM,
    SPLITS,
    assets_dir,
    assert_upstream,
    audit_data,
    data_dir,
    new_run,
    provenance,
    read_config,
    require_data,
    runtime_environment,
    runs_dir,
    sha256,
    split_rows,
    write_csv,
    write_json,
)


def asset_paths():
    roots = [
        assets_dir() / "checkpoints/Qwen-Image-Edit-2509" / part
        for part in ("vae", "transformer")
    ]
    roots += [
        assets_dir() / "checkpoints/Marigold-V2/depth/Log-stage2",
        assets_dir() / "checkpoints/Marigold-V2/qwen_text_embeddings",
    ]
    files = []
    for directory in roots:
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        found = sorted(
            p for p in directory.rglob("*") if p.is_file() and ".cache" not in p.parts
        )
        if not found:
            raise RuntimeError(f"Empty asset directory: {directory}")
        files.extend(found)
    if not (roots[2] / "trainables.safetensors").is_file():
        raise FileNotFoundError("Missing Log-stage2 checkpoint")
    for root in roots[:2]:
        if not (root / "config.json").is_file() or not list(root.glob("*.safetensors")):
            raise FileNotFoundError(f"Missing config/weights: {root}")
    prefix = "qwen_edit_2509_qwen_depth_realimg512"
    for suffix in ("prompt_embeds.pt", "prompt_mask.pt"):
        if not (roots[3] / f"{prefix}_{suffix}").is_file():
            raise FileNotFoundError(roots[3] / f"{prefix}_{suffix}")
    # The original Stage-2 baseline also works without the pair checkpoint.
    for extra in (
        "Marigold-V2/depth/Log-stage1/trainables.safetensors",
        "Qwen-Image-Edit-2509/model_index.json",
    ):
        path = assets_dir() / "checkpoints" / extra
        if path.is_file():
            files.append(path)
    return files


def validate_environment(require_cuda=True):
    from packaging.version import Version

    if sys.version_info[:2] != (3, 10):
        raise RuntimeError("Use the project's Python 3.10 environment")
    pins = re.findall(
        r'"([A-Za-z0-9_-]+)==([^" ]+)"', (UPSTREAM / "pyproject.toml").read_text()
    )
    pins += [("torch", "2.10.0"), ("torchvision", "0.25.0")]
    for name, expected in pins:
        actual = importlib.metadata.version(name).split("+")[0]
        if Version(actual) != Version(expected):
            raise RuntimeError(
                f"Official dependency mismatch: {name} {actual} != {expected}"
            )
    if require_cuda:
        import torch

        if not torch.cuda.is_available() or torch.version.cuda != "12.8":
            raise RuntimeError(
                "Default baseline requires accessible GPU and CUDA 12.8 PyTorch wheels"
            )


def index_assets():
    rows = [
        {
            "path": str(p.relative_to(assets_dir())),
            "bytes": p.stat().st_size,
            "mtime_ns": p.stat().st_mtime_ns,
            "sha256": sha256(p),
        }
        for p in asset_paths()
    ]
    write_json(
        ROOT / "manifests/assets.json", {"root": str(assets_dir()), "files": rows}
    )


def require_assets_index():
    path = ROOT / "manifests/assets.json"
    if not path.exists():
        raise RuntimeError("Run python main.py infer index-assets before experiments")
    manifest = json.loads(path.read_text())
    current = {str(p.relative_to(assets_dir())): p for p in asset_paths()}
    if set(current) != {r["path"] for r in manifest["files"]}:
        raise RuntimeError("Asset file set changed; inspect and re-index")
    for row in manifest["files"]:
        stat = current[row["path"]].stat()
        if stat.st_size != row["bytes"] or stat.st_mtime_ns != row["mtime_ns"]:
            raise RuntimeError(f"Asset changed: {row['path']}; inspect and re-index")


def doctor(output=None):
    report = provenance({"check": "doctor"})
    packages = [
        "torch",
        "torchvision",
        "diffusers",
        "accelerate",
        "numpy",
        "scikit-learn",
        "bitsandbytes",
    ]
    report["packages"] = {}
    for name in packages:
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = "not installed"
    try:
        import torch

        report["cuda_build"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        report["gpu_names"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
    except ImportError:
        report["cuda_available"] = False
        report["cuda_build"] = None
        report["gpu_names"] = []
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
            "--format=csv",
        ],
        text=True,
        capture_output=True,
    )
    report["nvidia_smi_exit_code"] = proc.returncode
    report["nvidia_smi"] = proc.stdout + proc.stderr
    report["data"] = [
        {k: v for k, v in row.items() if k != "missing"} for row in audit_data()
    ]
    if output:
        write_json(output, report)
    return report


def expected_prediction_names(ds):
    names = []
    for row in split_rows(ds):
        rgb = Path(row[0])
        stem = rgb.stem.replace("rgb_", "") if ds == "nyuv2" else rgb.stem
        names.append(str(rgb.with_name(f"pred_{stem}.npy")))
    return names


def read_official_metrics(official_run, datasets):
    output = []
    for ds in datasets:
        file = Path(official_run) / "metrics" / ds / "per_sample_metrics.csv"
        with file.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        expected = set(expected_prediction_names(ds))
        actual = [row["filename"] for row in rows]
        if len(actual) != len(expected) or set(actual) != expected:
            raise RuntimeError(
                f"Incomplete/duplicate predictions for {ds}: {len(actual)}/{len(expected)}"
            )
        metrics = {}
        for key in (
            "abs_relative_difference",
            "delta1_acc",
            "delta2_acc",
            "delta3_acc",
        ):
            values = [float(row[key]) for row in rows]
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"Nonfinite official metric in {ds}")
            metrics[key] = sum(values) / len(values)
        output.append({"dataset": ds, "n_images": len(rows), **metrics})
    return output


def collect_baseline(official_run, run, datasets):
    values = read_official_metrics(official_run, datasets)
    with (ROOT / "configs/paper_reference.csv").open() as f:
        paper = {r["dataset"]: r for r in csv.DictReader(f)}
    rows = []
    for row in values:
        ref = paper[row["dataset"]]
        a = float(ref["absrel"]) if ref["absrel"].strip() else None
        d = float(ref["delta1"]) if ref["delta1"].strip() else None
        if (a is not None and (not math.isfinite(a) or a < 0)) or (
            d is not None and (not math.isfinite(d) or not 0 <= d <= 1)
        ):
            raise ValueError("Paper values must use fractions, not percentages")
        diff = row["abs_relative_difference"] - a if a is not None else None
        rows.append(
            {
                "dataset": row["dataset"],
                "n_images": row["n_images"],
                "paper_absrel": a,
                "baseline_absrel": row["abs_relative_difference"],
                "absrel_difference": diff,
                "paper_delta1": d,
                "baseline_delta1": row["delta1_acc"],
                "delta1_difference": row["delta1_acc"] - d if d is not None else None,
                "investigate": abs(diff) > 0.005
                if diff is not None
                else "paper value missing",
                "status": "complete",
                "reason": "",
                "seed": 2025,
                "upstream_commit": assert_upstream(),
                "run_id": Path(run).name,
            }
        )
    write_csv(Path(run) / "baseline.csv", rows)
    # Preserve explicit unexecuted rows for datasets outside this run.
    selected = {r["dataset"]: r for r in rows}
    for ds in SPLITS:
        if ds not in selected:
            empty = {k: "" for k in rows[0]}
            empty.update(dataset=ds, status="not run", reason="excluded from this run")
            selected[ds] = empty
    write_csv(Path(run) / "baseline_all_datasets.csv", [selected[ds] for ds in SPLITS])
    flagged = [r for r in rows if r["investigate"] is True]
    if flagged:
        checklist = [
            "# Investigating a reproduction discrepancy",
            "",
            "Record the cause for each run in the order below. Keep the settings fixed.",
            "",
        ]
        for row in flagged:
            checklist += [
                f"## {row['dataset']} · AbsRel difference {row['absrel_difference']:+.8f}",
                "",
                "- [ ] Verify crop, mask, ground-truth units and split hashes",
                "- [ ] Check ETH3D resolution (1008 × 672 for inference and 2048 × 1360 for scoring)",
                "- [ ] Check PPD log RANSAC alignment with seed 42",
                "- [ ] Compare bf16, NF4, package versions and GPU",
                "- [ ] Confirm the official ensemble size of one",
                "",
                "Cause unresolved. Compare the logs with the settings in the paper.",
                "",
            ]
        (Path(run) / "investigation.md").write_text("\n".join(checklist))
    return rows


def run_baseline(datasets):
    validate_environment()
    require_data(datasets)
    require_assets_index()
    run = new_run("baseline", {**read_config(), "datasets": datasets})
    suffix = run.name.replace(".", "_")
    env = os.environ.copy()
    env.update(
        DEPTH_ASSETS_DIR=str(assets_dir()),
        MARIGOLD_DEPTH_EVAL_DATASET_ROOT=str(data_dir()),
        RUN_SUFFIX=suffix,
    )
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    cmd = ["bash", "evaluation/depth/run_infer_and_eval.sh"]
    if datasets != list(SPLITS):
        cmd += [
            str(assets_dir() / "checkpoints/Marigold-V2/depth/Log-stage2"),
            "",
            "1",
            "evaluation/config/inference_depth.yaml",
            ",".join(datasets),
            "true",
        ]
    write_json(
        run / "command.json",
        {
            "argv": cmd,
            "cwd": str(UPSTREAM),
            "env": {
                k: env[k]
                for k in (
                    "DEPTH_ASSETS_DIR",
                    "MARIGOLD_DEPTH_EVAL_DATASET_ROOT",
                    "RUN_SUFFIX",
                )
            },
        },
    )
    start = time.perf_counter()
    try:
        with (run / "official.log").open("w") as log:
            subprocess.run(
                cmd,
                cwd=UPSTREAM,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        matches = list((UPSTREAM / "output/eval_runs").glob(f"depth_*_{suffix}"))
        if len(matches) != 1:
            raise RuntimeError("Cannot identify the unique official run")
        rows = collect_baseline(matches[0], run, datasets)
        write_json(
            run / "status.json",
            {
                "status": "complete",
                "official_run": str(matches[0]),
                "wall_seconds": time.perf_counter() - start,
                "nfe_from_complete_prediction_count": sum(r["n_images"] for r in rows),
            },
        )
    except BaseException as exc:
        write_json(
            run / "status.json",
            {
                "status": "failed",
                "error": repr(exc),
                "wall_seconds": time.perf_counter() - start,
            },
        )
        raise
    return run


def run_parity(baseline_run):
    """Replay the SAME official dataloaders/RNG stream with only our encoder node."""
    from omegaconf import OmegaConf
    import numpy as np

    validate_environment()
    require_assets_index()
    baseline_run = Path(baseline_run).resolve()
    status = json.loads((baseline_run / "status.json").read_text())
    if status["status"] != "complete":
        raise RuntimeError("Need a completed baseline run")
    original_provenance = json.loads((baseline_run / "run.json").read_text())
    if original_provenance["upstream_commit"] != assert_upstream():
        raise RuntimeError("Baseline upstream commit differs")
    if (
        json.loads((baseline_run / "environment.json").read_text())
        != runtime_environment()
    ):
        raise RuntimeError(
            "Baseline hardware/runtime differs; use the same environment for parity"
        )
    if original_provenance["assets_manifest_sha256"] != sha256(
        ROOT / "manifests/assets.json"
    ):
        raise RuntimeError("Baseline assets differ")
    official_run = Path(status["official_run"])
    source = official_run / "predictions"
    cfg = OmegaConf.load(source / "config.yaml")
    # Saved config already has resolved runtime paths: restore its selector for main().
    runtime_paths = OmegaConf.to_container(cfg.paths, resolve=True)
    if "base_config" in cfg:
        del cfg["base_config"]
    cfg.paths = {"use_paths_from": "runtime", "runtime": runtime_paths}
    cfg.register_modules.append("methods.adapters")
    cfg.network_graph.QwenImageEncode["_target_"] = "PosteriorEncode"
    cfg.network_graph.QwenImageEncode.kwargs.update(
        {"mode": "sample", "temperature": 1.0, "capture": False}
    )
    run = new_run(
        "parity",
        {
            "baseline_run": str(baseline_run),
            "seed_policy": "official_global_stream",
            "temperature": 1,
            "datasets": original_provenance["settings"]["datasets"],
        },
    )
    dest = run / "predictions"
    cfg.paths.runtime.override_vis_dir = str(dest)
    OmegaConf.save(cfg, str(run / "config.yaml"))
    cmd = [
        sys.executable,
        "-m",
        "evaluation.depth.evaluate_pipeline",
        "--config",
        str(run / "config.yaml"),
        "--output_dir",
        str(dest),
        "--checkpoint",
        str(assets_dir() / "checkpoints/Marigold-V2/depth/Log-stage2"),
    ]
    with (run / "official.log").open("w") as log:
        subprocess.run(
            cmd, cwd=UPSTREAM, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    original = sorted(source.rglob("*.npy"))
    expected = {p.relative_to(source) for p in original}
    if not expected or expected != {p.relative_to(dest) for p in dest.rglob("*.npy")}:
        raise RuntimeError("Parity prediction file set mismatch")
    comparisons = []
    for path in original:
        a, b = np.load(path), np.load(dest / path.relative_to(source))
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise RuntimeError(f"Invalid parity arrays: {path}")
        comparisons.append(
            {
                "path": str(path.relative_to(source)),
                "bitwise_equal": bool(np.array_equal(a, b)),
                "max_abs_difference": float(np.max(np.abs(a - b))),
            }
        )
    write_csv(run / "comparison.csv", comparisons)
    passed = all(r["bitwise_equal"] for r in comparisons)
    write_json(
        run / "status.json",
        {"status": "complete", "passed": passed, "n_images": len(comparisons)},
    )
    if not passed:
        raise RuntimeError(f"Parity failed; do not start variability. See {run}")
    return run


def require_parity(datasets):
    current = provenance({})
    current_env = runtime_environment()
    for path in sorted(runs_dir().glob("parity_*/status.json"), reverse=True):
        status = json.loads(path.read_text())
        if not status.get("passed"):
            continue
        recorded = json.loads((path.parent / "run.json").read_text())
        keys = (
            "upstream_commit",
            "source_sha256",
            "assets_manifest_sha256",
            "packages",
        )
        same_env = (
            json.loads((path.parent / "environment.json").read_text()) == current_env
        )
        if (
            same_env
            and all(recorded.get(k) == current.get(k) for k in keys)
            and set(datasets).issubset(recorded["settings"]["datasets"])
        ):
            return
    raise RuntimeError(
        "No passing official-stream parity run for these inputs/code/environment. Run verify-parity first."
    )
