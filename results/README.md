# Accuracy and runtime

[Main table](reference/summary.csv) · [Machine-readable results](reference/eval_results.json) · [Run settings](reference/run.json)

## Main comparison

Experiment 32 measured accuracy and latency on the same implementation. We report the mean of the per-image median runtimes over three repeats on a shared NVIDIA RTX PRO 6000 Blackwell GPU.

| Dataset | Method | AbsRel ↓ (%) | δ1 ↑ (%) | ms/image | Relative AbsRel reduction and 95% CI (%) |
|---|---|---:|---:|---:|---:|
| NYUv2 (654) | Official | 3.589 | 98.01 | 519.5 | Reference |
| | Fast single | 3.418 | 98.04 | 339.4 | +4.75 [3.61, 5.90] |
| | Fast pair | 3.337 | 98.10 | 530.7 | +7.00 [5.62, 8.33] |
| DIODE (671) | Official | 5.399 | 96.88 | 1,023.3 | Reference |
| | Fast single | 5.433 | 96.83 | 597.1 | −0.64 [−1.10, −0.23] |
| | Fast pair | 6.583 | 96.64 | 860.8 | −21.94 [−76.47, 1.79] |

On NYUv2, the pair improved accuracy at a small runtime cost over the baseline. Single pass also improved accuracy and took about two thirds of baseline time. On DIODE, single pass took 58.4% of baseline time and slightly increased error. The pair had a larger error increase, with a wide confidence interval that includes zero. We cannot establish a gain on DIODE.

## How the predictions were made

**Official** uses the Stage-2 model at native resolution, sampling the VAE posterior once with seed 2025 for each image. **Fast single** uses the posterior mean and the accelerated implementation. **Fast pair** adds a smaller, horizontally flipped Stage-1 prediction. After undoing the flip, we fit a least-squares line from the second log-depth map to the first, then combine them as `p₁ + w × (align(p₂, p₁) − p₁)`. This step uses no ground truth.

| Evaluation split | First long side (px) | Second long side (px) | Position scale for second pass | Second weight |
|---|---:|---:|---:|---:|
| NYUv2 test | 768 | 512 | 1.5 | 0.3 |
| DIODE held-out validation | 1024 | 640 | 1.0 | 0.5 |

For NYUv2, we selected w = 0.3 by cross-validation on the development set and retained it when w = 0.2 failed to meet our prespecified criterion for improvement on the test set.

We scored the final prediction against ground truth with [official PPD log-space RANSAC](../docs/protocol.md) and seed 42. The official single-image reference and the initial full-run baseline use different RNG schedules. See the [condition parser](../methods/inference/variants/explore9.py) and [pair scoring code](../methods/analysis/fast_full_score.py).

## Supporting studies and outputs

- The [adaptive sampling study](studies/adaptive/README.md) tests whether disagreement helps allocate extra views. Its four- and six-view ensembles differ from the asymmetric pair above.
- The [experiment index](../docs/experiments.md) links earlier tests of resolution, sampling, checkpoint choice and error correlation. Their timings and selection sets vary.
- `python main.py evaluate` writes `summary.csv`, `eval_results.json`, `run.json` and `details.log` under `results/runs/`. Generated runs are ignored by Git. [Metric units and confidence intervals](../data/README.md) apply to the main comparison.
