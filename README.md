# Marigold V2 · Monocular depth accuracy and inference time

AI50201 · Principles of Deep Learning · Fall 2026

Does a second prediction justify its cost? On NYUv2, a single accelerated pass reduced AbsRel by **4.75%** at **65.3%** of baseline time. Combining two predictions reduced AbsRel by **7.00%** at **102.2%** of baseline time. On DIODE, both configurations ran faster, but neither improved AbsRel under the official scoring protocol.

[Main results](results/README.md) · [Pretrained weights](#pretrained-weights) · [Adaptive sampling](results/studies/adaptive/README.md) · [Experiment index](docs/experiments.md) · [Reproduction guide](docs/reproduction.md)

## Quick start

From the directory containing [main.py](main.py), run the following commands with Python 3.10. The first evaluation needs only CPU and NumPy.

```bash
python -m pip install -r requirements.txt
python main.py check
python main.py evaluate
```

This recomputes the comparison table from 1,325 images and checks all 36 rows, mean runtimes, timing ratios and confidence intervals against the archived results. The timings come from the original GPU measurements. Each run writes to a new directory in `results/runs/`.

To test whether disagreement predicts which images benefit from more views, run `python main.py adaptive`. This uses the four archived feature tables and does not fit a predictor.

## Pretrained weights

We used the public pretrained checkpoints without additional depth training. There is no team-trained depth checkpoint to submit. The CPU commands above use archived measurements and require no weights or raw images.

| Official source at the experiment revision | Role |
|---|---|
| [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) | Shared transformer and VAE |
| [Marigold V2 Log-stage2](https://huggingface.co/huawei-bayerlab/marigold-v2-0/tree/cdf9810fb690886391a63aec012b5f501064fb0d/depth/Log-stage2) | Official baseline, fast single and first pass of the pair |
| [Marigold V2 Log-stage1](https://huggingface.co/huawei-bayerlab/marigold-v2-0/tree/cdf9810fb690886391a63aec012b5f501064fb0d/depth/Log-stage1) | Second pass of the pair |

For new inference, the following commands fetch **22 files (45.64 GB)** from the pinned revisions, including prompt embeddings and configuration files. The first command previews the paths offline. Only `--execute` downloads files.

```bash
python main.py infer download-models
python -m pip install huggingface_hub==1.8.0
python main.py infer download-models --execute
```

The downloader verifies every file against the [size and SHA-256 manifest](manifests/model_files.json). To check an existing installation offline, run `python main.py infer download-models --verify-only`. See the [reproduction guide](docs/reproduction.md#pretrained-weights) for paths and GPU setup.

## Commands

Run `python main.py` for the command list or append `--help` to any command.

| Command | What it does | Requirements |
|---|---|---|
| `python main.py check` | Check split membership and file hashes | NumPy |
| `python main.py evaluate` | Recompute accuracy and timing tables | NumPy |
| `python main.py adaptive` | Measure correlations with two-view error and the gain from extra views | NumPy |
| `python main.py setup` | Restore the [pinned official source](third_party/README.md) offline | Git |
| `python main.py rescore --archive ../marigold-v2-baseline --limit 2` | Score two archived predictions per dataset across six methods | Official evaluation environment, original NPZ files and ground truth |
| `python main.py infer baseline --datasets nyuv2` | Run the official full NYUv2 baseline | Official environment, GPU, model weights and dataset |

See the [installation and data instructions](docs/reproduction.md) before using the last two commands. The repository excludes the large model binaries, raw datasets and prediction caches. The original accelerated runs used an in-memory LoRA merge. The CPU commands use recorded data and never modify model weights.

## Where to look

| Directory | Contents |
|---|---|
| [methods/](methods/README.md) | Inference, alignment, evaluation, and analysis code |
| [configs/](configs/) | [Inference settings](configs/experiment.json) and [table settings](configs/evaluation.json) |
| [data/](data/README.md) | Image lists, per-image scores and timings |
| [results/reference/](results/reference/) | [Reference CSV](results/reference/summary.csv), [summary JSON](results/reference/eval_results.json) and GPU run records |
| [results/studies/](results/studies/) | Supporting experiments, including adaptive sampling |
| [third_party/](third_party/README.md) | Marigold V2 Git bundle, license and attribution |
| [manifests/](manifests/) | Source paths, SHA-256 hashes, split selection and checkpoint revisions |

Run the CPU checks with `python -m unittest tests.test_submission -v` or open the [quick-start notebook](notebooks/colab_quickstart.ipynb). For the evaluation details, see the [protocol](docs/protocol.md).

## Project history

The [research branch](https://github.com/huiwonjeong0116/momonga/tree/research) preserves the previous main branch. The [original adaptive sampling work](https://github.com/huiwonjeong0116/momonga/tree/sgahn/adaptive) is also available. The [experiment index](docs/experiments.md) maps the three contributors’ studies to their locations in this version.
