"""Recompute aligned per-image scores from archived predictions using the original scorer."""

import argparse
import json
import os
from pathlib import Path

from . import fast_full_score as scorer
from ..common import new_run, sha256, split_rows, write_csv, write_json
from ..inference import screen
from .replay import DATA, REFERENCE, check, records, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, required=True, help="Directory containing results/runs"
    )
    parser.add_argument("--nyuv2-data", type=Path, help="Directory containing nyuv2/")
    parser.add_argument("--diode-data", type=Path, help="Directory containing diode/")
    parser.add_argument(
        "--limit",
        type=int,
        help="First N evaluation indices per dataset for a smoke test",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    archive = args.archive.resolve()
    settings = json.loads((REFERENCE / "run.json").read_text())["settings"]
    selected = splits()
    indices = {d: sorted(images)[: args.limit] for d, images in selected.items()}
    paths = {
        "nyuv2": args.nyuv2_data or archive / "assets/datasets/marigold_depth_eval",
        "diode": args.diode_data or archive / "cache/mskim/data",
    }
    run = new_run(
        "rescore",
        {
            "archive": str(archive),
            "data": {d: str(p.resolve()) for d, p in paths.items()},
            "indices": indices,
            "original_settings": settings,
            "baseline_seed": 2025,
            "model_manifests": {
                d: sha256(REFERENCE / d / "assets.json") for d in selected
            },
            "original_run_sha256": sha256(REFERENCE / "run.json"),
        },
    )
    print(f"RUN_DIR={run}", flush=True)
    try:
        rows, digests = [], {}
        for d, images in selected.items():
            check(
                tuple(settings["configs"][d]) == scorer.CFG[d],
                f"Method mismatch for {d}",
            )
            plain = [
                archive / p.removeprefix("{PROJECT_ROOT}/")
                for p in settings["plain_runs"][d]
            ]
            fast = archive / settings["fast_runs"][d].removeprefix("{PROJECT_ROOT}/")
            rgb = split_rows(d)
            check(
                all(rgb[i][0] == path for i, path in images.items()),
                f"Official split mismatch for {d}",
            )
            check(
                {int(r["index"]): r["rgb"] for r in records(fast / "images.csv")}
                == images,
                f"Archived image list mismatch for {d}",
            )
            os.environ["MARIGOLD_DEPTH_EVAL_DATASET_ROOT"] = str(paths[d].resolve())
            screen.DATASET = d
            scorer.eg.G.update(dataset=d, screen=screen, ds=screen.gt_dataset("test"))
            scorer.eg.RUNS[d] = list(map(str, plain))
            scorer.FAST[d] = str(fast)
            for i in indices[d]:
                for folder in [*plain, fast]:
                    path = folder / "predictions" / f"{i:04d}.npz"
                    if path.is_file():
                        digests[str(path.relative_to(archive))] = sha256(path)
                rows.extend(scorer.work((i, images[i])))
            print(d, len(indices[d]), "images scored", flush=True)
        write_json(run / "predictions_sha256.json", digests)
        write_csv(run / "per_image.csv", rows)
        reference = {
            (r["dataset"], int(r["index"]), r["method"]): r
            for r in records(DATA / "test/per_image.csv")
        }
        for row in rows:
            key = row["dataset"], row["index"], row["method"]
            for field, value in row.items():
                check(
                    str(value) == reference[key][field],
                    f"Score mismatch for {key}, {field}",
                )
        if args.limit is None:
            scorer.summarize(rows, run / "summary.csv")
            check(
                sha256(run / "summary.csv") == sha256(REFERENCE / "summary.csv"),
                "Table mismatch",
            )
        write_json(
            run / "status.json", {"status": "complete", "matched_rows": len(rows)}
        )
        print("Matched", len(rows), "reference rows")
    except Exception as exc:
        write_json(run / "status.json", {"status": "failed", "error": repr(exc)})
        raise
