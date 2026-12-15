# 공식 평가 프로토콜: 코드 기준

고정 커밋: `9926d93b0780de5f64bee20895b25a56a98ffbf8`.
아래 경로는 모두 `third_party/marigold-v2/` 기준입니다. 코드 조사 결과와 데이터에서 실제 관측한 값은 구분했습니다. 원본 데이터가 없으므로 이미지 파일별 실제 해상도·파일 수 검증은 아직 미실행입니다.

## 1. 범위와 데이터 split

기본 zero-shot monocular depth 평가만 대상으로 합니다. normals, completion, Hypersim edge, LayeredDepth-Syn은 별도 실험입니다.

| 데이터셋 | split 파일 및 근거 줄 | 이미지 수 | 평가 설정 근거 |
|---|---|---:|---|
| DIODE | `evaluation/data_split/diode_depth/diode_val_all_filename_list.txt:1–771` (validation indoor+outdoor) | 771 | `evaluation/depth/build_eval_subsets.py:89–100` |
| ETH3D | `evaluation/data_split/eth3d_depth/eth3d_filename_list.txt:1–454` | 454 | 같은 파일 `101–111` |
| KITTI | `evaluation/data_split/kitti_depth/eigen_test_files_with_gt.txt:1–697` (Eigen test, GT 있음) | 697 | 같은 파일 `112–124` |
| NYUv2 | `evaluation/data_split/nyu_depth/labeled/filename_list_test.txt:1–654` (labeled test) | 654 | 같은 파일 `125–136` |
| ScanNet | `evaluation/data_split/scannet_depth/scannet_val_sampled_list_800_1.txt:1–800` (sampled validation) | 800 | 같은 파일 `137–149` |

실제로 split 파일을 읽어 nonempty 행 수 및 고유 RGB 경로 수가 위와 일치함을 확인했습니다. `manifests/selection.json`에는 split SHA-256와 0-based 선택 인덱스를 기록했습니다.

공식 manifest 생성은 파일 누락 시 행을 건너뛰고(`evaluation/depth/evaluate_relative_testsets.py:310–376`), subset 생성도 예측이 있는 행만 남깁니다(`evaluation/depth/build_eval_subsets.py:167–195`). 따라서 실행 성공만으로 전체 재현이 보장되지 않습니다. 우리 런처는 실행 전 모든 파일, 실행 후 지표의 이름 집합·중복·개수를 검사합니다.

## 2. 입력 전처리와 GT

RGB는 PIL `convert('RGB')`로 읽어 CHW로 변환하고 `rgb / 255 * 2 - 1`로 정규화합니다. `marigoldv2/dataset/dataloading/util.py:7–22`, `marigoldv2/dataset/dataloading/transform.py:41–114`가 근거입니다.

| 데이터셋 | 벤치마크 RGB 전처리 | GT 처리와 마스크 | 코드 근거 |
|---|---|---|---|
| DIODE | 원본 해상도, 크기 변경 없음 | NPY depth(m), 제공 NPY mask ∩ `0.6 < d < 350`, Sobel `abs(dx)+abs(dy)>0.3` 픽셀 제외 | `evaluate_relative_testsets.py:110–143`; `src/dataset/diode_dataset.py:30–83`; `depth/eval.py:72–106` (앞 두 파일의 evaluation 경로는 아래 주 참조) |
| ETH3D | **H=672, W=1008**로 Lanczos4 resize | 원본 float32 binary GT H=4032,W=6048, inf→0. 기본 범위 마스크 후 `d>0.01`. 채점 전에 GT·mask·예측 모두 **H=1360,W=2048 nearest** 변환 | `evaluation/depth/evaluate_relative_testsets.py:261–303`; `evaluation/src/dataset/eth3d_dataset.py:25–58`; `evaluation/depth/eval.py:109–144` |
| KITTI | bottom-center **H=352,W=1216** benchmark crop | PNG `/256` m, GT도 benchmark crop. Eigen mask: y `[int(.3324324H):int(.91351351H)]`, x `[int(.0359477W):int(.96405229W)]`, `0.1<d<80` | `evaluation/depth/evaluate_relative_testsets.py:182–222`; `evaluation/src/dataset/kitti_dataset.py:47–117`; `evaluation/depth/eval.py:64–65` |
| NYUv2 | 원본 해상도, 크기 변경 없음 | PNG `/1000` m, raw GT 사용. Eigen mask `[45:471,41:601]`, `0.1<d<10` | `evaluation/depth/evaluate_relative_testsets.py:146–179`; `evaluation/src/dataset/nyu_dataset.py:38–54`; `evaluation/depth/eval.py:66–67` |
| ScanNet | 원본 해상도, 크기 변경 없음 | PNG `/1000` m, loader의 범위 마스크 ∩ `0.01<d<10` | `evaluation/depth/evaluate_relative_testsets.py:225–258`; `evaluation/src/dataset/scannet_dataset.py:19–37`; `evaluation/depth/eval.py:68–69` |

DIODE 행의 축약 경로는 각각 `evaluation/depth/evaluate_relative_testsets.py`, `evaluation/src/dataset/diode_dataset.py`, `evaluation/depth/eval.py`입니다.
리사이즈 구현은 `marigoldv2/dataset/dataloading/transform.py:16–31,118–135` 및 `marigoldv2/dataset/dataloading/util.py:25–46`입니다. RGB Lanczos는 OpenCV `INTER_LANCZOS4`, depth/mask는 nearest입니다.

공통 loader 범위 마스크는 `evaluation/src/dataset/base_depth_dataset.py:203–207`, raw GT 선택은 `evaluation/depth/eval.py:278–285`입니다. NYUv2의 filled depth는 loader가 읽지만 최종 채점에 쓰는 것은 `depth_raw_linear`입니다. 입력 transform에 있는 GT percentile 정규화는 모델 RGB 입력의 정규화가 아니며, 최종 GT 평가 단위(m)와 혼동하지 않습니다.

벤치마크는 `SaveDepthNpy.resize_to_orig_res=False` 기본값으로 출력합니다 (`marigoldv2/validation/validate_steps.py:462–473`, `evaluation/depth/evaluate_relative_testsets.py:96–107`). PPD 런처에서는 추가 resize를 끕니다 (`evaluation/depth/run_infer_and_eval.sh:48–55,67–76`). 폴더용 `scripts/infer.py`의 16배수 resize/원해상도 복구 정책을 벤치마크에 섞지 않습니다.

## 3. 정렬과 clipping

기본 런처는 `USE_PPD_PROTOCOL=true`, `alignment=ppd_ransac_log`입니다 (`evaluation/depth/run_infer_and_eval.sh:24–29,48–55,85–95`).

1. ETH3D 채점 크기 변경 → 데이터셋 범위 mask → DIODE gradient filter 순으로 적용합니다 (`evaluation/depth/eval.py:297–315`).
2. 모델 출력 `p`는 affine log-depth입니다. **예측에 다시 log를 취하지 않습니다.** GT만 `log(d+1e-6)`로 변환합니다 (`evaluation/src/util/alignment.py:91–103`, `evaluation/depth/eval.py:364–374`).
3. 유효 픽셀에서 `log(d+1e-6) ≈ s*p+t`를 RANSAC으로 적합합니다. sklearn `PolynomialFeatures(degree=1,include_bias=False)` + `RANSACRegressor(max_trials=1000,random_state=42)`입니다 (`evaluation/depth/eval.py:54–57,158–189`).
4. 예외 시 s=1,t=0으로 fallback합니다. scale≤0이면 GT/pred 평균 비율로 scale을 계산하고 shift=0으로 둡니다. 이 공식 동작을 임의로 수정하지 않습니다.
5. `exp(s*p+t)-1e-6`로 m 단위 depth를 복원한 뒤 `[1e-3, max(GT_valid)]`로 clip하고 마지막으로 `>=1e-6`을 적용합니다 (`evaluation/depth/eval.py:147–155,374–389`).

least-square는 기본값이 아닙니다. PPD를 끄면 `least_square_log` 분기로 바뀝니다. 원형 Marigold의 선형 depth scale/shift 방식을 기본 평가로 대체하지 않습니다.

## 4. 지표 및 집계

유효 픽셀 집합을 M, metric depth 예측을 d̂, GT를 d라 두면:

- `AbsRel = mean_(i∈M)(|d̂_i - d_i| / d_i)`.
- `δk = mean_(i∈M)(max(d̂_i/d_i, d_i/d̂_i) < 1.25^k)`, k=1,2,3. 비교는 strict `<`입니다.

계산 함수를 직접 import합니다. 근거: `evaluation/src/util/metric.py:49–59,115–142`.
최종 공식 평가 CLI가 저장하는 지표는 **AbsRel, δ1, δ2, δ3**입니다 (`evaluation/depth/eval.py:47–52,391–405`). inference YAML에 SqRel/RMSE/log10 등이 열거되어 있어도 별도 scoring CLI의 실제 지표 목록과 다릅니다.

데이터셋 점수는 이미지별 metric의 산술평균입니다. 유효 픽셀 수로 이미지 간 가중평균하지 않습니다 (`evaluation/src/util/metric.py:22–43`, `evaluation/depth/summarize_eval_metrics.py:74–105`). CSV는 fraction 단위로 저장하며 δ1=0.98을 98.0으로 저장하지 않습니다. 논문 값의 단위 변환은 사람이 명시적으로 수행합니다.

## 5. 기본 모델과 추론 설정

| 항목 | 값 | 코드 근거 |
|---|---|---|
| 공개 checkpoint | `depth/Log-stage2` | `evaluation/depth/run_infer_and_eval.sh:24` |
| ensemble | **1**. 예측 하나를 저장하며 ensemble 반복/결합 없음 | `evaluation/depth/evaluate_relative_testsets.py:96–107`; `marigoldv2/validation/validate_steps.py:95–110` |
| batch size / GPU 수 | 1 / 1 | `evaluation/depth/evaluate_pipeline.py:255–262`; `evaluation/depth/run_infer_and_eval.sh:26` |
| step / NFE | fixed timestep에서 DiT forward 1회, `499/1000`을 bf16으로 계산 | `marigoldv2/experiments/20260316_qwen_depth/network_graph.py:140–205` |
| precision | VAE bf16, DiT compute bf16, transformer 기본 NF4. 일부 모듈은 공식 loader의 예외 정책 적용 | `marigoldv2/experiments/20260316_qwen_depth/component_loader.py:130–157,182–223`; `evaluation/config/inference_depth.yaml:15–18` |
| decoder 출력 | RGB 채널 평균을 depth 출력으로 사용 | `evaluation/config/inference_depth.yaml:40–47`; `network_graph.py:208–223` |
| 저장 dtype | float32 `.npy` | `marigoldv2/validation/validate_steps.py:533,593` |
| seed | 기본 2025 | `evaluation/depth/evaluate_pipeline.py:232–238` |

YAML `num_inference_steps=1`, `guidance_scale=1.0`의 근거는 `evaluation/config/inference_depth.yaml:33–39`입니다. 실제 step 클래스는 반복 scheduler 없이 직접 transformer 한 번을 호출합니다. 이를 diffusion의 여러 noise step으로 해석하지 않습니다.

## 6. 랜덤성이 들어오는 지점

| 위치 | 기본 평가에서의 역할 | 코드 근거 |
|---|---|---|
| RGB VAE encode | `vae.encode(...).latent_dist.sample()`의 posterior noise | `marigoldv2/experiments/20260316_qwen_depth/network_graph.py:31–44` |
| DiT step | 별도 `randn` 초기 latent나 scheduler noise 없음. 인코딩 latent에서 고정 t forward | 같은 파일 `140–205` |
| QwenDepthEncode | GT 인코딩에는 sample이 있지만 **기본 추론 graph에 포함되지 않음** | 같은 파일 `47–80`; `evaluation/config/inference_depth.yaml:28–47` |
| Python/NumPy/Torch/CUDA seed | 모델 생성·checkpoint 로드 후, dataloader 생성 전에 모두 2025로 설정 | `evaluation/depth/evaluate_pipeline.py:196–238` |
| dataloader | worker seed와 전역 RNG 소비, 기본 생성 worker 4. shuffle=False. subset이면 seed=42 사용 | `evaluation/depth/evaluate_relative_testsets.py:633–641,708`; `evaluation/depth/evaluate_pipeline.py:242–262`; `marigoldv2/dataset/manifest/manifest_transforms.py:8–14` |
| RANSAC | inference seed와 독립된 `random_state=42` | `evaluation/depth/eval.py:54–57` |
| JPEG/flip augmentation | 구현은 있으나 평가 transform에서는 JPEG 기본 0%, random flip 미포함 | `marigoldv2/dataset/dataloading/transform.py:41–74`; 각 데이터셋의 transform 목록 |
| model 초기화 | loader의 LoRA gaussian 초기화는 checkpoint 읽기 전 발생. 공개 trainables를 정상 로드해야 함 | `component_loader.py:230–243`; `evaluation/depth/evaluate_pipeline.py:169–219` |
| GPU 커널 | cuDNN deterministic=True, benchmark=False, CUBLAS 설정 있음. 모든 연산의 비트 결정성을 강제하는 설정은 아님 | `evaluation/depth/evaluate_pipeline.py:3–5,233–238` |

**seed=2025를 각 이미지마다 다시 설정하면 공식 전체 실행의 RNG 흐름과 달라집니다.** 공식 baseline은 seed를 한 번 설정하고 dataloader 순서대로 RNG를 소비합니다. `predict(..., seeds=...)`는 seed별 독립 비교를 위한 API이며, 전체 baseline과의 일치는 `verify-parity`가 동일 dataloader·순서·전역 RNG로 재생해 검사합니다. 이 GPU 검증은 아직 미실행입니다.

## 7. 변동성 실험에서 고정한 정의

이 절은 공식 protocol에 덧붙인 연구 설계이며 공식 baseline을 바꾸지 않습니다.

- 선택: `SHA256(salt:dataset:index:rgb_relative_path)` 순서의 첫 50장. salt와 실제 인덱스는 config/manifest에 저장했습니다. temperature 실험은 그 목록의 앞 20장입니다.
- seed: 2025–2034, 모든 이미지·temperature에서 같은 집합.
- T=0 또는 mean 모드: μ. T=1 sample: 공식 `posterior.sample()` 그대로. 나머지 T: `μ + T·σ·ε`. 원 posterior 분산 σ²와 유효 sampling 분산 T²σ²를 구분합니다.
- 각 seed 예측을 공식 방식으로 GT에 개별 정렬·clip한 뒤, 유효 픽셀의 population std(ddof=0)를 계산합니다. 단위는 m입니다.
- “상위 5%”를 명확히 하기 위해 pixel std의 p95와 상위 ceil(0.05N)개 평균을 모두 기록합니다.
- seed별 AbsRel/δ1 평균·std, 고정 단일 seed=2025, posterior mean, 10개 평균 결과를 각각 저장합니다.
- 10개 평균은 **raw log-depth 출력의 산술평균 후 한 번 정렬**입니다. GT로 개별 정렬된 depth를 평균해 앙상블 점수로 보고하지 않습니다.
- posterior 통계는 latent 공간 `[1,C,1,h,w]`이며 픽셀 depth uncertainty가 아닙니다. μ, σ² 및 정규화된 μ, σ²를 모두 보관합니다.
- NFE는 DiT forward 수로 정의하고 VAE encode/decode 횟수는 별도 필드로 기록합니다. API 시간은 CUDA synchronize를 포함한 wall time이고 `encode`의 부모 `predict` 시간과 중복 합산하지 않습니다.
