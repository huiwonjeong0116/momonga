# Experiment index

Start with the [main comparison](../results/README.md) or the [reproduction guide](reproduction.md). The 50 numbered studies below retain each contributor’s original numbering. The final comparison uses the measurements from hwjeong experiment 32. Earlier studies used different configurations and timing conditions. Some modules require archived predictions.

## Analysis and validation by hwjeong

| ID | Study | Code |
|---|---|---|
| 01 | Initial baseline run | [`run`](../methods/analysis/pilot/run.py) |
| 02 | Small gains from averaging VAE samples | [`run`](../methods/analysis/pilot/run.py) |
| 03 | Overnight search completed on NYUv2 only | [`night_experiments`](../methods/analysis/pilot/night_experiments.py) |
| 04 | Manual review of backlighting and flare on DIODE | [`diode_lighting_review`](../methods/analysis/outdoor/diode_lighting_review.py) |
| 05 | Outdoor rescoring by scan and evaluation of Stage-1 alone | [`outdoor_rescore`](../methods/analysis/outdoor/outdoor_rescore.py), [`outdoor_scan_ci`](../methods/analysis/outdoor/outdoor_scan_ci.py) |
| 06 | Checking predicted ensemble gains | [`ensemble_gain`](../methods/analysis/ensemble/ensemble_gain.py), [`ensemble_gain_check`](../methods/analysis/ensemble/ensemble_gain_check.py) |
| 07 | Upper bounds for image selection and fixed weights | [`weight_bound`](../methods/analysis/selection/weight_bound.py), [`weight_bound_groups`](../methods/analysis/selection/weight_bound_groups.py) |
| 08 | Error correlations among discarded variants | [`variant_diversity`](../methods/analysis/ensemble/variant_diversity.py) |
| 09 | Stage-2 with flipped Stage-1 under two alignment methods | [`pair_check`](../methods/analysis/ensemble/pair_check.py) |
| 10 | Sensitivity of DIODE scores to the RANSAC seed | [`ransac_stability`](../methods/analysis/diagnostics/ransac_stability.py) |
| 11 | Two small passes under a fixed time budget | [`equal_time`](../methods/analysis/comparisons/equal_time.py) |
| 12 | Diagnosing early termination in RANSAC | [`ransac_cause`](../methods/analysis/diagnostics/ransac_cause.py) |
| 13 | Rescoring candidates with a common protocol | [`final_table`](../methods/analysis/comparisons/final_table.py) |
| 14 | Spatial structure of residual errors | [`residual_error`](../methods/analysis/diagnostics/residual_error.py) |
| 15 | Screening smaller second inputs | [`explore9`](../methods/inference/variants/explore9.py) |
| 16 | Accuracy and latency of asymmetric pairs on evaluation images | [`explore9`](../methods/inference/variants/explore9.py), [`pair_latency`](../methods/analysis/timing/pair_latency.py), [`asym_eval`](../methods/analysis/selection/asym_eval.py) |
| 17 | High error correlation across DIODE prompts | [`explore2`](../methods/inference/augmentation/explore2.py), [`prompt_diode`](../methods/analysis/outdoor/prompt_diode.py) |
| 18 | Adding a third low-resolution prediction | [`explore9`](../methods/inference/variants/explore9.py), [`third_member`](../methods/analysis/ensemble/third_member.py) |
| 19 | Correcting the extremes of the depth range | [`range_correction`](../methods/analysis/diagnostics/range_correction.py) |
| 20 | Quantifying errors attributable to output saturation | [`saturation`](../methods/analysis/diagnostics/saturation.py) |
| 21 | Converting checkpoints with different output formats | [`other_ckpt`](../methods/analysis/diagnostics/other_ckpt.py) |
| 22 | Cross-validation of fusion weights and low-frequency blending | [`asym_fusion`](../methods/analysis/selection/asym_fusion.py) |
| 23 | Testing a common position scale for the second pass | [`explore9`](../methods/inference/variants/explore9.py), [`unified_second`](../methods/analysis/ensemble/unified_second.py) |
| 24 | Checking the predicted weight against measured gains | [`asym_fusion`](../methods/analysis/selection/asym_fusion.py), [`weight_formula`](../methods/analysis/selection/weight_formula.py) |
| 25 | Explaining observed gains and ranking unseen configurations | [`two_number_law`](../methods/analysis/correlation/two_number_law.py), [`law_figure`](../methods/analysis/correlation/law_figure.py) |
| 26 | Testing the error ratio and correlation on evaluation images | [`eval_law`](../methods/analysis/correlation/eval_law.py) |
| 27 | Discrepancy between squared and absolute errors | [`law_gap`](../methods/analysis/correlation/law_gap.py) |
| 28 | Robust alternatives to pixelwise error correlation | [`robust_rho`](../methods/analysis/correlation/robust_rho.py) |
| 29 | Pair latency under variable GPU load | [`pair_latency_fast`](../methods/analysis/timing/pair_latency_fast.py) |
| 30 | Confidence intervals for the main comparisons | [`final_significance`](../methods/analysis/comparisons/final_significance.py) |
| 31 | Nine-repeat timing study of the NYUv2 pair | [`pair_latency_fast`](../methods/analysis/timing/pair_latency_fast.py) |
| 32 | Full evaluation using the accelerated implementation | [`pair_latency_fast`](../methods/analysis/timing/pair_latency_fast.py), [`pair_latency_fast_summary`](../methods/analysis/timing/pair_latency_fast_summary.py), [`fast_full_score`](../methods/analysis/fast_full_score.py) |

## Inference and acceleration by mskim

| ID | Study | Code |
|---|---|---|
| 01 | Screening the 768-pixel input | [`screen`](../methods/inference/screen.py), [`analyze`](../methods/inference/tables/analyze.py), [`explore2`](../methods/inference/augmentation/explore2.py), [`cond_table`](../methods/inference/tables/cond_table.py) |
| 02 | Accelerating inference | [`predeq_check`](../methods/inference/acceleration/predeq_check.py), [`latency_ab`](../methods/inference/timing/latency_ab.py), [`screen`](../methods/inference/screen.py), [`analyze`](../methods/inference/tables/analyze.py) |
| 03 | Horizontal flip augmentation | [`explore4`](../methods/inference/augmentation/explore4.py), [`ensemble2`](../methods/inference/fusion/ensemble2.py), [`explore3`](../methods/inference/augmentation/explore3.py), [`latency_flip`](../methods/inference/timing/latency_flip.py), [`batch_check`](../methods/inference/timing/batch_check.py) |
| 04 | Multi-resolution ensembles | [`explore2`](../methods/inference/augmentation/explore2.py), [`ensemble2`](../methods/inference/fusion/ensemble2.py), [`explore3`](../methods/inference/augmentation/explore3.py) |
| 05 | Outdoor failure analysis and gating | [`explore3`](../methods/inference/augmentation/explore3.py), [`outdoor_analysis`](../methods/inference/outdoor/outdoor_analysis.py), [`flip_gate`](../methods/inference/fusion/flip_gate.py) |
| 06 | Averaging over random seeds | [`experiments`](../methods/experiments.py) |
| 07 | Allocating extra predictions to difficult images | [`explore2`](../methods/inference/augmentation/explore2.py), [`adaptive`](../methods/inference/fusion/adaptive.py) |
| 08 | Input transformation ensembles | [`explore3`](../methods/inference/augmentation/explore3.py), [`ensemble2`](../methods/inference/fusion/ensemble2.py), [`explore4`](../methods/inference/augmentation/explore4.py), [`cond_table`](../methods/inference/tables/cond_table.py), [`explore5`](../methods/inference/augmentation/explore5.py), [`best_table2`](../methods/inference/tables/best_table2.py) |
| 09 | Inference settings | [`explore2`](../methods/inference/augmentation/explore2.py), [`cond_table`](../methods/inference/tables/cond_table.py), [`explore5`](../methods/inference/augmentation/explore5.py), [`explore6`](../methods/inference/augmentation/explore6.py) |
| 10 | Three guidance strategies | [`explore4`](../methods/inference/augmentation/explore4.py), [`cond_table`](../methods/inference/tables/cond_table.py), [`explore5`](../methods/inference/augmentation/explore5.py), [`explore6`](../methods/inference/augmentation/explore6.py) |
| 11 | High-resolution tiling | [`explore2`](../methods/inference/augmentation/explore2.py), [`cond_table`](../methods/inference/tables/cond_table.py) |
| 12 | Token merging | [`screen`](../methods/inference/screen.py), [`analyze`](../methods/inference/tables/analyze.py) |
| 13 | Postprocessing | [`explore2`](../methods/inference/augmentation/explore2.py), [`posthoc`](../methods/inference/fusion/posthoc.py) |
| 14 | Scaling positional encodings | [`explore7`](../methods/inference/variants/explore7.py), [`cond_table`](../methods/inference/tables/cond_table.py) |
| 15 | Attention temperature | [`explore7`](../methods/inference/variants/explore7.py), [`cond_table`](../methods/inference/tables/cond_table.py) |
| 16 | Combining Stage-1 and Stage-2 predictions | [`explore8`](../methods/inference/variants/explore8.py), [`stage_table`](../methods/inference/tables/stage_table.py), [`best_table3`](../methods/inference/tables/best_table3.py) |
| 17 | Further inference acceleration | [`latency_ab4`](../methods/inference/timing/latency_ab4.py), [`fast_eval`](../methods/inference/acceleration/fast_eval.py) |
| 99 | Comparison table | [`best_table`](../methods/inference/tables/best_table.py), [`best_table2`](../methods/inference/tables/best_table2.py) |

## Adaptive sampling by sgahn

This study extends mskim experiment 07. The [collector](../methods/analysis/adaptive/collect.py) builds per-image tables for two, four and six views. The [original analysis](../methods/analysis/adaptive/analyze.py) compares selection rules. Run `python main.py adaptive` to [recompute correlations](../methods/analysis/adaptive/replay.py) from the [archived tables](../results/studies/adaptive/README.md).
