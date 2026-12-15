# Code guide

[main.py](../main.py) dispatches commands through [commands.py](commands.py). The source files below are the best starting points. Some historical modules depend on large caches or run IDs from the original team environment.

| Command | Code path |
|---|---|
| `evaluate` | [CLI](../scripts/evaluate.py) → [score loading and timing](analysis/replay.py) → [paired bootstrap](analysis/summary.py) |
| `adaptive` | [Rank correlation analysis](analysis/adaptive/replay.py) → [archived view tables](../results/studies/adaptive/) |
| `rescore` | [CLI](../scripts/rescore.py) → [NPZ and ground truth](analysis/rescore.py) → [fusion and scoring](analysis/fast_full_score.py) |
| `infer` | [CLI](cli.py) → [official baseline](runtime.py) or [variability and randomness](experiments.py) |

The Python interface is [DepthExperiment](api.py). `encode` returns the encoding and posterior statistics, `predict` returns individual maps, and `evaluate` applies the [official alignment and metrics](evaluation.py).

## Experiments by topic

| Topic | Modules |
|---|---|
| Inference and alignment | [screen.py](inference/screen.py), [ensemble.py](inference/ensemble.py) |
| Inputs and inference conditions | [augmentation](inference/augmentation/), [variants](inference/variants/), [final condition parser](inference/variants/explore9.py) |
| Acceleration and latency | [acceleration](inference/acceleration/), [individual timings](inference/timing/), [pair timings](analysis/timing/) |
| Fusion and selection | [fusion](inference/fusion/), [ensemble](analysis/ensemble/), [selection](analysis/selection/) |
| Adaptive sampling | [initial rule](inference/fusion/adaptive.py), [extended study](analysis/adaptive/) |
| Error structure | [correlation](analysis/correlation/), [diagnostics](analysis/diagnostics/) |
| Outdoor results | [policies](inference/outdoor/), [lighting and scans](analysis/outdoor/) |
| Early runs and tables | [pilot](analysis/pilot/), [tables](inference/tables/), [comparisons](analysis/comparisons/) |

The [experiment index](../docs/experiments.md) preserves the original numbering. Names such as `hwjeong`, `mskim` and `sgahn` in archived paths identify the owners of the original runs.
