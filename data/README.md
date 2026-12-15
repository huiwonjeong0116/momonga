# Data and units

| File | Contents |
|---|---|
| `dev/nyuv2.csv` | Indices and RGB paths of 100 development images from NYUv2 train |
| `test/nyuv2.csv` | All 654 NYUv2 test images |
| `dev/diode_dev100.txt` | Original validation indices for 100 DIODE development images |
| `test/diode_rest671.txt` and `test/diode.csv` | The remaining 671 images, including 281 indoor and 390 outdoor images |
| `test/per_image.csv` | 7,950 rows covering 1,325 images and six methods |
| `test/*_latency.csv` | 11,925 timing records covering three conditions and three repeats per image |

Indices start at zero. NYUv2 train and test each have their own index space, so we check split names and RGB paths. For DIODE, the two sets of indices partition 0–770 without overlap. Here, DIODE test means our held-out validation subset. Image-level checks do not establish independence across scenes.

## Reading the tables

- Per-image `absrel` and `delta1` are fractions. `ls` is diagnostic AbsRel after least-squares alignment. `first_mad` and `second_mad` measure the mean absolute difference between the plain and accelerated predictions for each member.
- The summary reports equally weighted image means as percentages. `off42` and `ls` are relative error reductions under official and least-squares alignment, respectively. Each equals `100 × (1 − mean method error / mean reference error)`. A positive value indicates lower error. `d1` gives the δ1 difference in percentage points.
- Accuracy intervals use 5,000 paired bootstrap draws over NYUv2 scenes or DIODE scans with seed 2025. Runtime intervals use 5,000 paired image draws with seed 0. Raw timings are in seconds. The reported ratio divides the two mean runtimes.
- The plain and fast implementations use different inference paths. `fast pair lstsq` uses the same predictions as `fast pair` and a different numerical implementation of the alignment. DIODE indoor and outdoor rows are subsets of DIODE.
- The [adaptive study](../results/studies/adaptive/README.md) uses separate six-view tables. Its 100-image development set is a subset of the 795 labeled NYUv2 training images. Do not sum those two counts.
