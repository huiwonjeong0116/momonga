# Depth evaluation protocol

The references below use paths relative to [Marigold V2](../third_party/README.md) at commit `9926d93b0780de5f64bee20895b25a56a98ffbf8`. Run `python main.py setup` to inspect the original source. The default benchmark covers zero-shot monocular depth. Our [main comparison](../results/README.md) uses two of the five datasets and a separate seed schedule.

## 1. Official splits

| Dataset | Split list under `evaluation/data_split/` | Images | `evaluation/depth/build_eval_subsets.py` lines |
|---|---|---:|---|
| DIODE validation, indoor and outdoor | `diode_depth/diode_val_all_filename_list.txt:1–771` | 771 | 89–100 |
| ETH3D | `eth3d_depth/eth3d_filename_list.txt:1–454` | 454 | 101–111 |
| KITTI Eigen test with ground truth | `kitti_depth/eigen_test_files_with_gt.txt:1–697` | 697 | 112–124 |
| NYUv2 labeled test | `nyu_depth/labeled/filename_list_test.txt:1–654` | 654 | 125–136 |
| ScanNet sampled validation | `scannet_depth/scannet_val_sampled_list_800_1.txt:1–800` | 800 | 137–149 |

Counts reflect nonempty records and unique RGB paths in the split files. See [selection.json](../manifests/selection.json) for split hashes and zero-based indices. The final DIODE comparison holds out 671 validation images after reserving 100 for development. NYUv2 development uses 100 training images.

Manifest creation can skip missing files (`evaluation/depth/evaluate_relative_testsets.py:310–376`). Subset creation retains only available predictions (`evaluation/depth/build_eval_subsets.py:167–195`). Our launcher checks the files before inference and checks the names, counts and duplicates in the resulting metrics.

## 2. Preprocessing and valid depth

RGB uses PIL `convert('RGB')`, channel-first layout and `rgb / 255 * 2 - 1`. See `marigoldv2/dataset/dataloading/util.py:7–46` and `marigoldv2/dataset/dataloading/transform.py:16–31,41–135`. RGB resampling uses OpenCV Lanczos4 where specified. Depth and masks use nearest neighbors. Dimensions below are height × width.

The last column gives line ranges in `evaluation/depth/evaluate_relative_testsets.py`, `evaluation/src/dataset/<name>_dataset.py` and `evaluation/depth/eval.py`, in that order.

| Dataset | Input | Depth in meters and mask | Source lines |
|---|---|---|---|
| DIODE | Native | NPY depth and supplied mask, `0.6 < d < 350`. Exclude pixels with a sum of absolute Sobel derivatives above 0.3. | 110–143, `diode` 30–83, 72–106 |
| ETH3D | Lanczos4 to 672 × 1008 | Binary float32 GT at 4032 × 6048. Replace infinity with zero, intersect the loader mask with `d > 0.01` and resample depth, mask and prediction to 1360 × 2048 for scoring. | 261–303, `eth3d` 25–58, 109–144 |
| KITTI | Bottom-center crop to 352 × 1216 | Crop PNG depth identically and divide by 256. Apply `0.1 < d < 80` and the Eigen crop, with rows `int(.3324324H):int(.91351351H)` and columns `int(.0359477W):int(.96405229W)`. | 182–222, `kitti` 47–117, 64–65 |
| NYUv2 | Native | Raw PNG depth divided by 1000. Apply `0.1 < d < 10` and the Eigen crop `[45:471, 41:601]`. | 146–179, `nyu` 38–54, 66–67 |
| ScanNet | Native | PNG depth divided by 1000. Intersect the loader mask with `0.01 < d < 10`. | 225–258, `scannet` 19–37, 68–69 |

The loader creates a depth range mask (`evaluation/src/dataset/base_depth_dataset.py:203–207`). Scoring uses `depth_raw_linear`, including for NYUv2 where filled depth is also available (`evaluation/depth/eval.py:278–285`). The input transform's percentile normalization of GT has no effect on the RGB normalization or scoring units.

The benchmark uses `SaveDepthNpy.resize_to_orig_res=False` and the PPD launcher disables additional resizing. See `marigoldv2/validation/validate_steps.py:462–473`, `evaluation/depth/evaluate_relative_testsets.py:96–107` and `evaluation/depth/run_infer_and_eval.sh:48–55,67–76`. The standalone folder inference script uses a different resize policy.

## 3. Alignment and clipping

The launcher selects `USE_PPD_PROTOCOL=true` and `ppd_ransac_log` by default (`evaluation/depth/run_infer_and_eval.sh:24–29,48–55,85–95`). The following line references are in `evaluation/depth/eval.py`.

1. Apply the ETH3D resize, dataset depth range and DIODE gradient filter where applicable (297–315).
2. Use the model output `p` directly as affine log depth and transform only the ground truth to `log(d + 1e-6)` (364–374 and `evaluation/src/util/alignment.py:91–103`).
3. Fit `s × p + t` to the transformed GT on valid pixels. The implementation uses degree-one polynomial features without a bias column and `RANSACRegressor(max_trials=1000, random_state=42)` (54–57, 158–189).
4. On an exception, use `s=1` and `t=0`. For a nonpositive fitted scale, use the ratio of GT and prediction means and set the shift to zero (158–189).
5. Convert back to meters with `exp(s × p + t) − 1e-6`. Clip to `[1e-3, max(valid GT)]` and apply a final floor of `1e-6` (147–155, 374–389).

Disabling PPD selects `least_square_log`. We report that alignment separately for diagnosis. Pair fusion fits one prediction to another without GT before scoring.

## 4. Metrics

Compute these statistics over valid pixels, then take the unweighted mean over images.

- `AbsRel = mean(abs(pred − gt) / gt)`.
- `δk = mean(max(pred / gt, gt / pred) < 1.25^k)` for k = 1, 2, 3. The inequality is strict.

The scoring CLI reports AbsRel and all three thresholds. See `evaluation/src/util/metric.py:22–43,49–59,115–142`, `evaluation/depth/eval.py:47–52,391–405` and `evaluation/depth/summarize_eval_metrics.py:74–105`. Per-image files use fractions. See [table units and bootstrap settings](../data/README.md) for the final analysis.

## 5. Default inference

Here `network_graph.py` and `component_loader.py` are under `marigoldv2/experiments/20260316_qwen_depth/`.

| Setting | Default | Code |
|---|---|---|
| Checkpoint | `depth/Log-stage2` | `evaluation/depth/run_infer_and_eval.sh:24` |
| Predictions | One, without ensembling | `evaluation/depth/evaluate_relative_testsets.py:96–107`, `marigoldv2/validation/validate_steps.py:95–110` |
| Batch and GPUs | One image on one GPU | `evaluation/depth/evaluate_pipeline.py:255–262`, `evaluation/depth/run_infer_and_eval.sh:26` |
| Step | One DiT call at fixed timestep 499/1000, guidance scale 1.0 | `network_graph.py:140–205`, `evaluation/config/inference_depth.yaml:33–39` |
| Precision | BF16 VAE and DiT compute, NF4 transformer weights with loader exceptions | `component_loader.py:130–157,182–223`, `evaluation/config/inference_depth.yaml:15–18` |
| Decoder | Mean over RGB channels | `network_graph.py:208–223`, `evaluation/config/inference_depth.yaml:40–47` |
| Output | Float32 NPY | `marigoldv2/validation/validate_steps.py:533,593` |

## 6. Sources of variation

- The RGB encoder calls `vae.encode(...).latent_dist.sample()`. The transformer consumes this latent directly, without a separate random initialization or scheduler noise. The GT encoder is absent from the default inference graph (`network_graph.py:31–80,140–205` and `evaluation/config/inference_depth.yaml:28–47`).
- LoRA initialization occurs before loading the checkpoint. The launcher seeds Python, NumPy, PyTorch and CUDA with 2025 after loading weights and before constructing the data loader (`component_loader.py:230–243` and `evaluation/depth/evaluate_pipeline.py:169–238`).
- The loader has four workers and no shuffle. Worker initialization consumes random numbers. Subset selection uses seed 42 (`evaluation/depth/evaluate_relative_testsets.py:633–641,708`, `evaluation/depth/evaluate_pipeline.py:242–262` and `marigoldv2/dataset/manifest/manifest_transforms.py:8–14`).
- Evaluation omits random flips and uses zero JPEG augmentation probability (`marigoldv2/dataset/dataloading/transform.py:41–74`). RANSAC has an independent seed of 42 (`evaluation/depth/eval.py:54–57`).
- cuDNN deterministic mode, disabled benchmarking and the cuBLAS configuration reduce GPU variability without guaranteeing bitwise identity across all operations (`evaluation/depth/evaluate_pipeline.py:3–5,233–238`).

The official full run seeds once. The main comparison resets seed 2025 for each baseline image. The `verify-parity` command replays the full-run data order and RNG sequence. Independent calls to `predict` use the supplied seeds.

## 7. Variability study

The [study design](../configs/experiment.json) adds the following measurements to the default protocol.

- Sort images by `SHA256(salt:dataset:index:rgb_relative_path)`. Use the first 50 for the seed comparison and the first 20 for the temperature sweep. Use seeds 2025–2034 across images and temperatures.
- Use the posterior mean μ for mean mode or temperature zero. At T = 1 sample directly from the official posterior. Otherwise use `μ + T × σ × ε`. The original variance is σ² and the effective sampling variance is T²σ².
- Align and clip each prediction separately for pixelwise population standard deviation in meters. Record its valid-pixel mean, 95th percentile and mean over the largest `ceil(0.05N)` values.
- Compare seed-level AbsRel and δ1 means and standard deviations with seed 2025, the posterior mean and the ten-sample ensemble. Average the raw log predictions before aligning the ensemble once.
- Save the original and normalized posterior means and variances in latent space `[1,C,1,h,w]`. These measure latent variation, distinct from depth uncertainty in meters.
- Count DiT forwards as model evaluations and track VAE encodes and decodes separately. Timings include CUDA synchronization. The time for `predict` already includes nested calls to `encode`.
