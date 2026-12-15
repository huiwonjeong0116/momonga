"""Fixed-image randomness checks and variability measurements, with reusable cache."""

from __future__ import annotations

import json

import numpy as np

from .common import (
    ROOT,
    SPLITS,
    data_dir,
    new_run,
    read_config,
    require_data,
    select_indices,
    sha256,
    split_path,
    split_rows,
    write_csv,
    write_json,
)


def load_gt_dataset(dataset):
    from omegaconf import OmegaConf
    from evaluation.src.dataset import DatasetMode, get_dataset

    cfg = {
        "name": "nyu_depth" if dataset == "nyuv2" else f"{dataset}_depth",
        "disp_name": dataset,
        "dir": dataset,
        "filenames": str(split_path(dataset)),
    }
    if dataset == "nyuv2":
        cfg["eigen_valid_mask"] = True
    elif dataset == "kitti":
        cfg.update(kitti_bm_crop=True, valid_mask_crop="eigen")
    return get_dataset(OmegaConf.create(cfg), str(data_dir()), DatasetMode.EVAL)


def save_selection():
    cfg = read_config()
    selected = {
        "method": cfg["selection_method"],
        "salt": cfg["selection_salt"],
        "index_base": 0,
        "temperature_subset": "first 20 entries of each 50-entry selection",
        "datasets": {},
    }
    for ds in SPLITS:
        rows = split_rows(ds)
        selected["datasets"][ds] = {
            "split_sha256": sha256(split_path(ds)),
            "samples": [
                {"index": i, "rgb": rows[i][0]}
                for i in select_indices(ds, cfg["n_images"])
            ],
        }
    write_json(ROOT / "manifests/selection.json", selected)
    return selected


def selection():
    path = ROOT / "manifests/selection.json"
    if not path.exists():
        return save_selection()
    saved = json.loads(path.read_text())
    for ds, data in saved["datasets"].items():
        if data["split_sha256"] != sha256(split_path(ds)):
            raise RuntimeError("Split changed; do not silently replace selected images")
        expected = select_indices(ds, read_config()["n_images"])
        if [s["index"] for s in data["samples"]] != expected:
            raise RuntimeError("Selection/config mismatch")
    return saved


def spatial_statistics(aligned, mask):
    std = np.std(np.stack(aligned).astype(np.float64), axis=0, ddof=0)
    values = std[np.asarray(mask, dtype=bool)]
    if not values.size:
        raise ValueError("Empty evaluation mask")
    k = max(1, int(np.ceil(0.05 * values.size)))
    return {
        "pixel_std_mean_m": float(values.mean()),
        "pixel_std_p95_m": float(np.percentile(values, 95)),
        "pixel_std_top5_mean_m": float(np.sort(values)[-k:].mean()),
    }


def _record_cache(path, pred, result):
    np.savez_compressed(path, prediction_log=pred, aligned_depth_m=result.aligned_depth)


def run_variability(datasets, include_temperature=True):
    from .api import DepthExperiment
    from .runtime import require_assets_index, require_parity

    cfg = read_config()
    require_data(datasets)
    require_assets_index()
    require_parity(datasets)
    selected = selection()
    run = new_run(
        "variability",
        {**cfg, "datasets": datasets, "include_temperature": include_temperature},
    )
    write_json(run / "selection.json", selected)
    cache = ROOT / "cache" / run.name
    cache.mkdir(parents=True)
    write_json(cache / "run.json", json.loads((run / "run.json").read_text()))
    rows, seed_rows = [], []
    api = DepthExperiment(datasets[0], run)
    try:
        for ds in datasets:
            api.dataset = ds
            dataset = load_gt_dataset(ds)
            for rank, entry in enumerate(selected["datasets"][ds]["samples"]):
                i = entry["index"]
                gt_data = dataset[i]
                gt = gt_data["depth_raw_linear"].squeeze().numpy()
                mask = gt_data["valid_mask_raw"].squeeze().numpy()
                image = data_dir() / ds / entry["rgb"]
                out = cache / ds / f"{i:06d}"
                out.mkdir(parents=True)
                write_json(
                    out / "image.json",
                    {
                        **entry,
                        "dataset": ds,
                        "rgb_sha256": sha256(image),
                        "input_files_sha256": {
                            s: sha256(data_dir() / ds / s)
                            for s in split_rows(ds)[i]
                            if s != "None"
                        },
                    },
                )
                mean_pred = api.predict(image, 1, [cfg["seeds"][0]], "mean", 0)[0]
                mean_eval = api.evaluate(mean_pred, gt, mask)
                _record_cache(
                    out / "posterior_mean_prediction.npz", mean_pred, mean_eval
                )
                encoding = {k: v.numpy() for k, v in api.last_encoding.items()}
                np.savez_compressed(out / "posterior.npz", **encoding)
                posterior_std = np.sqrt(encoding["posterior_variance"])
                temperatures = [1]
                if include_temperature and rank < cfg["temperature_n_images"]:
                    temperatures += [t for t in cfg["temperatures"] if t != 1]
                for temperature in temperatures:
                    folder = out / f"temperature_{temperature:g}"
                    folder.mkdir()
                    preds = api.predict(
                        image, len(cfg["seeds"]), cfg["seeds"], "sample", temperature
                    )
                    evaluations = []
                    for seed, pred in zip(cfg["seeds"], preds):
                        result = api.evaluate(pred, gt, mask)
                        evaluations.append(result)
                        _record_cache(folder / f"seed_{seed}.npz", pred, result)
                        seed_rows.append(
                            {
                                "dataset": ds,
                                "index": i,
                                "temperature": temperature,
                                "seed": seed,
                                **result.metrics,
                                "scale": result.scale,
                                "shift": result.shift,
                                "cache": str(
                                    (folder / f"seed_{seed}.npz").relative_to(ROOT)
                                ),
                            }
                        )
                    # No GT enters the ensemble: average raw affine-log predictions first.
                    ensemble_pred = np.mean(
                        np.stack(preds).astype(np.float64), axis=0
                    ).astype(np.float32)
                    ensemble = api.evaluate(ensemble_pred, gt, mask)
                    _record_cache(
                        folder / "ensemble_raw_log_mean.npz", ensemble_pred, ensemble
                    )
                    stats = spatial_statistics(
                        [r.aligned_depth for r in evaluations], evaluations[0].mask
                    )
                    absrel = [r.metrics["abs_relative_difference"] for r in evaluations]
                    delta1 = [r.metrics["delta1_acc"] for r in evaluations]
                    row = {
                        "dataset": ds,
                        "index": i,
                        "rgb": entry["rgb"],
                        "temperature": temperature,
                        "n_seeds": len(preds),
                        "valid_pixels": int(evaluations[0].mask.sum()),
                        **stats,
                        "absrel_seed_mean": float(np.mean(absrel)),
                        "absrel_seed_std": float(np.std(absrel, ddof=0)),
                        "absrel_seed_range": float(np.ptp(absrel)),
                        "delta1_seed_mean": float(np.mean(delta1)),
                        "delta1_seed_std": float(np.std(delta1, ddof=0)),
                        "single_absrel": absrel[0],
                        "single_delta1": delta1[0],
                        "mean_absrel": mean_eval.metrics["abs_relative_difference"],
                        "mean_delta1": mean_eval.metrics["delta1_acc"],
                        "ensemble_absrel": ensemble.metrics["abs_relative_difference"],
                        "ensemble_delta1": ensemble.metrics["delta1_acc"],
                        "posterior_std_mean": float(posterior_std.mean()),
                        "posterior_std_max": float(posterior_std.max()),
                        "status": "complete",
                        "reason": "",
                        "run_id": run.name,
                    }
                    rows.append(row)
                    write_csv(run / "variability.csv", rows)
                    write_csv(run / "seed_metrics.csv", seed_rows)
                    print(
                        f"{ds} {rank + 1}/{cfg['n_images']} T={temperature:g}",
                        flush=True,
                    )
        write_json(run / "status.json", {"status": "complete", "rows": len(rows)})
    except BaseException as exc:
        write_json(
            run / "status.json",
            {"status": "failed", "error": repr(exc), "completed_rows": len(rows)},
        )
        raise
    variability_report(rows, run)
    return run


def variability_report(rows, run):
    lines = [
        "# Preliminary variability study",
        "",
        f"Run `{run.name}`. See `run.json` in this directory for settings and provenance.",
        "",
        "## 1. Do changes in the seed affect accuracy?",
        "",
        "We use population standard deviations (ddof=0) and weight images equally. These descriptive statistics do not establish significance or causality.",
        "",
        "| Dataset | Images | Mean pixel SD (m) | Mean AbsRel SD across seeds | Mean AbsRel range across seeds | Mean δ1 SD across seeds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        subset = [r for r in rows if r["dataset"] == ds and r["temperature"] == 1]
        vals = [
            np.mean([r[k] for r in subset])
            for k in (
                "pixel_std_mean_m",
                "absrel_seed_std",
                "absrel_seed_range",
                "delta1_seed_std",
            )
        ]
        lines.append(
            f"| {ds} | {len(subset)} | " + " | ".join(f"{v:.8f}" for v in vals) + " |"
        )
    lines += [
        "",
        "## 2. Single sample, posterior mean and ten-sample average",
        "",
        "The single sample uses seed 2025. We average ten raw log-depth predictions before aligning once.",
        "",
        "| Dataset | Single AbsRel / δ1 | Posterior mean AbsRel / δ1 | Ten-sample AbsRel / δ1 | Lowest AbsRel |",
        "|---|---:|---:|---:|---|",
    ]
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        subset = [r for r in rows if r["dataset"] == ds and r["temperature"] == 1]
        means = {
            m: [
                float(np.mean([r[f"{m}_{k}"] for r in subset]))
                for k in ("absrel", "delta1")
            ]
            for m in ("single", "mean", "ensemble")
        }
        best = min(means, key=lambda m: means[m][0])
        lines.append(
            f"| {ds} | "
            + " | ".join(f"{a:.8f} / {d:.8f}" for a, d in means.values())
            + f" | {best} |"
        )
    lines += [
        "",
        "## 3. temperature sweep",
        "",
        "All temperatures use the same 20 images and ten seeds. The full T=1 result covers 50 images and is reported separately.",
        "",
        "| Dataset | T | Images | Pixel SD (m) | Mean AbsRel | Mean δ1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    selected = selection()
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        ids = {
            s["index"]
            for s in selected["datasets"][ds]["samples"][
                : read_config()["temperature_n_images"]
            ]
        }
        for temp in read_config()["temperatures"]:
            subset = [
                r
                for r in rows
                if r["dataset"] == ds and r["temperature"] == temp and r["index"] in ids
            ]
            if subset:
                vals = [
                    np.mean([r[k] for r in subset])
                    for k in (
                        "pixel_std_mean_m",
                        "absrel_seed_mean",
                        "delta1_seed_mean",
                    )
                ]
                lines.append(
                    f"| {ds} | {temp:g} | {len(subset)} | "
                    + " | ".join(f"{v:.8f}" for v in vals)
                    + " |"
                )
    lines += [
        "",
        "Only evaluated datasets appear above. Masking, clipping and alignment affect depth variability. Latent variability is measured separately.",
    ]
    (run / "variability_report.md").write_text("\n".join(lines) + "\n")


def run_randomness(datasets):
    from .api import DepthExperiment
    from .runtime import require_assets_index

    require_data(datasets)
    require_assets_index()
    run = new_run(
        "randomness", {"datasets": datasets, "seeds": [2025, 2026], "temperature": 1}
    )
    api = DepthExperiment(datasets[0], run)
    results = []
    selected = selection()
    for ds in datasets:
        api.dataset = ds
        entry = selected["datasets"][ds]["samples"][0]
        image = data_dir() / ds / entry["rgb"]
        predictions = api.predict(image, 3, [2025, 2025, 2026], "sample", 1)
        means = api.predict(image, 2, [2025, 2026], "mean", 1)
        out = ROOT / "cache" / run.name / ds
        out.mkdir(parents=True)
        for n, pred in enumerate([*predictions, *means]):
            np.save(out / f"check_{n}.npy", pred)
        pairs = [
            ("same_seed_sample", predictions[0], predictions[1]),
            ("different_seed_sample", predictions[0], predictions[2]),
            ("different_seed_mean", means[0], means[1]),
        ]
        for name, a, b in pairs:
            results.append(
                {
                    "dataset": ds,
                    "index": entry["index"],
                    "test": name,
                    "bitwise_equal": bool(np.array_equal(a, b)),
                    "max_abs_difference": float(np.max(np.abs(a - b))),
                    "mean_abs_difference": float(np.mean(np.abs(a - b))),
                }
            )
    write_csv(run / "randomness.csv", results)
    write_json(run / "status.json", {"status": "complete"})
    lines = [
        "# Randomness checks",
        "",
        f"Run `{run.name}`. Each check uses the first selected image in each dataset.",
        "",
        "| Dataset | Check | Bitwise equal | Maximum absolute difference | Mean absolute difference |",
        "|---|---|---|---:|---:|",
    ]
    lines += [
        f"| {r['dataset']} | {r['test']} | {r['bitwise_equal']} | {r['max_abs_difference']:.9g} | {r['mean_abs_difference']:.9g} |"
        for r in results
    ]
    lines += [
        "",
        "Matching posterior-mean predictions across seeds supports the VAE sampling hypothesis on these inputs. Other devices and kernels may differ.",
    ]
    (run / "randomness_check.md").write_text("\n".join(lines) + "\n")
    return run
