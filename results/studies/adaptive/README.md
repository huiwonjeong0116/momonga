# Can two views tell us when to run more?

This study by sgahn extends [mskim experiment 07](../../../docs/experiments.md). It asks which images should receive extra predictions at a fixed budget. The [main comparison](../../README.md) uses a different two-pass configuration.

## Reproduce the correlations

Run `python main.py adaptive` from the project root. This CPU command verifies the four archived tables and computes Spearman correlations with `d2_u`, the mean absolute deviation of the two aligned views from their average. Gain is the two-view AbsRel minus the four- or six-view AbsRel. A positive gain means that more views reduced error.

| Split | Images | Two-view error | Gain from 2 to 4 | Gain from 2 to 6 |
|---|---:|---:|---:|---:|
| [NYUv2 development](table_nyu_train.csv) | 100 | 0.3964 | −0.0271 | −0.1253 |
| [NYUv2 full train](table_nyu_train795.csv) | 795 | 0.2057 | 0.0080 | 0.0577 |
| [NYUv2 test](table_nyu_test.csv) | 654 | 0.2228 | 0.0152 | 0.0026 |
| [DIODE held-out validation](table_diode_rest.csv) | 671 | 0.3674 | −0.0408 | −0.0790 |

The 100 development images are part of the 795 training images. Disagreement tracked current error more closely than the gain from extra views. On both evaluation splits, its absolute correlation with gain was below 0.08.

## Original experiments

The [collector](../../../methods/analysis/adaptive/collect.py) aligns each view to the first before averaging. Each pair consists of a prediction and its flipped counterpart. NYUv2 uses 768, 896 and Stage-1 at 896. DIODE uses 1024, 896 and Stage-1 at 1024 with position scale 0.87.

| Evaluation set | AbsRel reduction from 2 to 4 views | AbsRel reduction from 2 to 6 views |
|---|---:|---:|
| NYUv2 | 1.50% | 4.14% |
| DIODE | 0.74% | 2.51% |

These reductions apply when every image gets the extra views. The [original analysis](../../../methods/analysis/adaptive/analyze.py) compared random allocation, an oracle using the true gain, individual features and learned selection rules using 16 features. The team tested ridge regression, a small MLP and gradient boosting. The [first analysis](analysis_v1.txt) includes within-set and cross-dataset tests. The [larger study](analysis_v2_train795.txt) used 100, 200, 400 and 795 NYUv2 training images.

The tested rules did not consistently beat random allocation across evaluation sets and budgets. GPU latency for an adaptive policy was not measured. The CPU command reproduces the correlations only, without fitting the original predictors.
