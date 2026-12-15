# Reproducing the results

Run commands from the directory containing [main.py](../main.py).

| Goal | Command | Inputs |
|---|---|---|
| Verify the main table and its confidence intervals | `python main.py evaluate` | Included scores and timings, NumPy |
| Check adaptive sampling correlations | `python main.py adaptive` | Included feature tables, NumPy |
| Recompute scores from predictions | `python main.py rescore --archive PATH` | Official environment, original NPZ files and ground truth |
| Run the original baseline and variability study | `python main.py infer` with a subcommand | Official environment, GPU, checkpoints and data |

## 1. Rebuild the tables on CPU

```bash
python -m pip install -r requirements.txt
python main.py check
python main.py evaluate
python main.py adaptive
python -m unittest tests.test_submission -v
```

The [summary code](../methods/analysis/summary.py) computes the table from 7,950 per-image scores. Each run has a new directory under `results/runs/`. The complete run checks 36 summary rows against the [reference table](../results/reference/summary.csv), including the comparisons on indoor and outdoor DIODE. It also checks the original runtime means, three ratios and their intervals. This step reuses recorded GPU timings.

To limit the evaluation, copy [evaluation.json](../configs/evaluation.json), set `datasets` to `["nyuv2"]` or `["diode"]` and pass the copy with `--config`. Use both datasets for the full comparison. See [data definitions](../data/README.md) and the [adaptive sampling study](../results/studies/adaptive/README.md) for units and interpretation.

## 2. Prepare the official environment for rescoring or inference

The original environment ran Linux, Python 3.10.22, PyTorch 2.10.0+cu128 and CUDA 12.8. Use a separate environment for this step.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python main.py setup
python -m pip install -r requirements-gpu.txt
python -m pip install --no-deps -e third_party/marigold-v2 -e .
python -m pip check
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
```

The setup command uses Git to restore the [pinned code](../third_party/README.md) from a local bundle. It checks the commit and tracked files if a checkout already exists. Python packages and weights are separate.

### Pretrained weights

New inference requires the public Qwen transformer and VAE, the Marigold V2 checkpoints and their prompt embeddings. The [source manifest](../manifests/model_sources.json) pins both Hugging Face revisions. The [file manifest](../manifests/model_files.json) lists the exact paths, byte counts and SHA-256 hashes. The project uses the released depth parameters without further training.

The full set occupies 45.64 GB before datasets, caches and temporary download space. The GPU requirements include `huggingface_hub==1.8.0`. To download separately, install just that package. The preview and offline verification use the Python standard library.

```bash
python main.py infer download-models
python main.py infer download-models --execute
```

The default layout under the project root is

```text
assets/checkpoints/
├── Qwen-Image-Edit-2509/
│   ├── model_index.json
│   ├── transformer/
│   └── vae/
└── Marigold-V2/
    ├── depth/
    │   ├── Log-stage1/trainables.safetensors
    │   └── Log-stage2/trainables.safetensors
    └── qwen_text_embeddings/
```

Set `DEPTH_ASSETS_DIR` to the parent of `checkpoints/` before running any commands to use another location. Stage-2 is used for the baseline and first prediction. The [second-pass loader](../methods/inference/variants/explore8.py) uses Stage-1 and the original Qwen VAE. If you already have Stage-1 in the original research cache, you can link that file to the Stage-1 path above before running the downloader.

The downloader requests only missing files, without a login token. It stops on restricted access or a size or SHA-256 mismatch. Inspect any mismatched file and move it aside before retrying. To verify all files again without a network connection, run

```bash
python main.py infer download-models --verify-only
```

Weights are unnecessary for CPU evaluation, adaptive correlations and rescoring previously saved predictions. Rescoring still requires the external predictions and ground truth described below.

## 3. Rescore archived predictions on CPU

Use the original project directory containing `results/runs/` as the archive. This example scores two images per dataset when the archive is a sibling directory.

```bash
CUDA_VISIBLE_DEVICES="" python main.py rescore --archive ../marigold-v2-baseline --limit 2
```

- The archive replaces `{PROJECT_ROOT}` in the `plain_runs` and `fast_runs` paths in the [original run record](../results/reference/run.json).
- The defaults look for `assets/datasets/marigold_depth_eval/nyuv2` and `cache/mskim/data/diode` inside the archive. Set `--nyuv2-data` and `--diode-data` to the respective parent directories of `nyuv2/` and `diode/` to override them.
- Omit `--limit` to score all 1,325 images. The command checks all six methods per image and compares the final table only for a full run. The large NPZ files and ground truth are excluded from this repository.

## 4. Run the official baseline and variability study

Review the [data access notes](dataset_access.md) and [protocol](protocol.md). Prepare the [pretrained weights](#pretrained-weights) first. The default paths are `assets/checkpoints/` for weights and `assets/datasets/marigold_depth_eval/` for data. You can override the assets directory with `DEPTH_ASSETS_DIR` and the data root with `MARIGOLD_DEPTH_EVAL_DATASET_ROOT`.

```bash
python main.py infer doctor
python main.py infer audit-data
python main.py infer index-assets
python main.py infer baseline --datasets nyuv2
```

Set `BASELINE_RUN` to the run directory printed by the baseline. Verify the encoder against that run before starting the variability study.

```bash
python main.py infer verify-parity "$BASELINE_RUN"
python main.py infer select
python main.py infer randomness --datasets nyuv2
python main.py infer variability --datasets nyuv2
```

The parity check replays the official random number sequence and compares the predictions bit for bit. The [experiment settings](../configs/experiment.json) specify 50 images, ten seeds and a 20-image subset for the temperature sweep. The original `--datasets diode` benchmark uses all 771 validation images. The [main comparison](../results/README.md) excludes the 100 development images and resets the inference seed per image.

## 5. Provenance and verification scope

The [source map](../manifests/source_map.json) records the project revision, original paths and file hashes. Some local experiments had no separate commit. We replaced server-specific paths in archived metadata with portable paths. The reference timings are stored in `results/reference/<dataset>/status.json`.

The migration checks cover the complete CPU table, the adaptive correlations and a four-image rescore across all six conditions. They do not include full NPZ rescoring, new GPU inference or reinstalling the GPU stack from scratch. The [initial runs](../results/studies/initial/), [significance checks](../results/studies/final_significance/), [equal-pass comparisons](../results/studies/equal_pass/), [development analysis](../results/studies/two_number_law/) and [evaluation analysis](../results/studies/eval_law/) remain available. The [paper reference file](../configs/paper_reference.csv) is for manual entry.
