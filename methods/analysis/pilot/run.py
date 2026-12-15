"""GPU 0 pipeline; smoke is a single-image diagnostic, never a full baseline."""

import argparse
import json
import os
from pathlib import Path
import time
import traceback

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MARIGOLD_RUN_OWNER", "hwjeong")

from methods.common import (
    ROOT,
    assets_dir,
    data_dir,
    new_run,
    select_indices,
    sha256,
    split_rows,
    write_csv,
    write_json,
    runs_dir,
)

os.environ.setdefault("DEPTH_ASSETS_DIR", str(assets_dir()))


def smoke():
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from marigoldv2.core.builder import build_transforms
    from methods.api import DepthExperiment, prepare_image
    from methods.experiments import load_gt_dataset, spatial_statistics
    from methods.runtime import require_assets_index, validate_environment
    from methods.common import require_data
    from methods.sampling import seeded

    validate_environment()
    require_data(["nyuv2"])
    require_assets_index()
    index = select_indices("nyuv2")[0]
    row = split_rows("nyuv2")[index]
    run = new_run(
        "smoke",
        {
            "dataset": "nyuv2",
            "index": index,
            "seeds": [2025, 2026, 2027],
            "temperature": 1,
            "scope": "single_image_diagnostic_not_baseline",
        },
    )
    print(f"RUN_DIR={run}", flush=True)
    out = ROOT / "cache/hwjeong" / run.name
    out.mkdir(parents=True)
    write_json(
        out / "input.json",
        {
            "index": index,
            "rgb": row[0],
            "files_sha256": {s: sha256(data_dir() / "nyuv2" / s) for s in row},
        },
    )
    api = DepthExperiment("nyuv2", run)
    image = data_dir() / "nyuv2" / row[0]
    item = load_gt_dataset("nyuv2")[index]
    gt, mask = [
        item[k].squeeze().numpy() for k in ("depth_raw_linear", "valid_mask_raw")
    ]
    start = time.perf_counter()
    try:
        # Build the unmodified official graph against exactly the same frozen components.
        api._load()
        official_cfg = OmegaConf.load(
            str(ROOT / "third_party/marigold-v2/evaluation/config/inference_depth.yaml")
        )
        original_graph = build_transforms(official_cfg.network_graph, "network_graph")
        batch = {"rgb_norm": prepare_image(image, "nyuv2"), "out": {}}
        torch.cuda.synchronize()
        official_start = time.perf_counter()
        with (
            seeded(2025),
            torch.no_grad(),
            torch.amp.autocast("cuda", dtype=torch.bfloat16),
        ):
            original_graph(batch)
        torch.cuda.synchronize()
        official_seconds = time.perf_counter() - official_start
        reference = (
            batch["out"]["depth_rel_pred_m11"].detach().float().cpu().numpy().squeeze()
        )
        np.save(out / "official_seed_2025.npy", reference)
        preds = api.predict(image, 3, [2025, 2026, 2027], "sample", 1)
        for seed, pred in zip([2025, 2026, 2027], preds):
            np.save(out / f"sample_seed_{seed}.npy", pred)
        same = api.predict(image, 1, [2025], "sample", 1)[0]
        means = api.predict(image, 2, [2025, 2026], "mean", 1)
        np.save(out / "sample_seed_2025_repeat.npy", same)
        for seed, pred in zip([2025, 2026], means):
            np.save(out / f"mean_seed_{seed}.npy", pred)
        np.savez_compressed(
            out / "posterior.npz",
            **{k: v.numpy() for k, v in api.last_encoding.items()},
        )
        checks = {
            "official_api_bitwise_equal": bool(np.array_equal(reference, preds[0])),
            "official_api_max_abs_diff": float(np.max(np.abs(reference - preds[0]))),
            "same_seed_sample_equal": bool(np.array_equal(preds[0], same)),
            "different_seed_sample_equal": bool(np.array_equal(preds[0], preds[1])),
            "different_seed_mean_equal": bool(np.array_equal(*means)),
        }
        write_json(run / "randomness.json", checks)
        ensemble = np.stack(preds).astype(np.float64).mean(0).astype(np.float32)
        predictions = [(f"sample_{s}", p) for s, p in zip([2025, 2026, 2027], preds)]
        predictions += [("posterior_mean", means[0]), ("ensemble_3", ensemble)]
        rows, aligned = [], []
        for name, pred in predictions:
            result = api.evaluate(pred, gt, mask)
            rows.append({"method": name, "index": index, **result.metrics})
            np.savez_compressed(
                out / f"{name}_evaluated.npz",
                prediction_log=pred,
                aligned_depth_m=result.aligned_depth,
                valid_mask=result.mask,
            )
            if name.startswith("sample_"):
                aligned.append(result.aligned_depth)
        write_csv(run / "metrics.csv", rows)
        write_json(run / "variability.json", spatial_statistics(aligned, result.mask))
        write_json(
            run / "official_timing.json",
            {
                "seconds": official_seconds,
                "nfe": 1,
                "counts": {"vae_encode": 1, "dit": 1, "vae_decode": 1},
            },
        )
        passed = (
            checks["official_api_bitwise_equal"]
            and checks["same_seed_sample_equal"]
            and checks["different_seed_mean_equal"]
        )
        write_json(
            run / "status.json",
            {
                "status": "complete",
                "passed": passed,
                "wall_seconds": time.perf_counter() - start,
                "cache": str(out),
                "total_dit_calls_including_official": api.total["dit"] + 1,
            },
        )
        if not passed:
            raise RuntimeError(
                "Single-image parity/randomness failed; full baseline must not start"
            )
        return run
    except BaseException as exc:
        write_json(
            run / "status.json",
            {
                "status": "failed",
                "error": repr(exc),
                "wall_seconds": time.perf_counter() - start,
                "cache": str(out),
            },
        )
        (run / "exception.txt").write_text(traceback.format_exc())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "baseline", "parity", "variability"])
    parser.add_argument("--baseline-run", type=Path)
    args = parser.parse_args()
    before = set(runs_dir().glob("*/status.json"))
    try:
        if args.stage == "smoke":
            result = smoke()
        elif args.stage == "baseline":
            from methods.runtime import run_baseline

            result = run_baseline(["nyuv2"])
        elif args.stage == "parity":
            from methods.runtime import run_parity

            if args.baseline_run is None:
                parser.error("parity requires --baseline-run")
            result = run_parity(args.baseline_run)
        else:
            from methods.experiments import run_variability

            result = run_variability(["nyuv2"])
        print(result, flush=True)
    except BaseException as exc:
        for path in set(runs_dir().glob("*/status.json")) - before:
            if json.loads(path.read_text()).get("status") == "started":
                write_json(path, {"status": "failed", "error": repr(exc)})
                (path.parent / "exception.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
