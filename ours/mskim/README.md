# ours/mskim: inference-time improvements of Marigold V2

Frozen model, no training. Metric: official PPD log RANSAC (AbsRel, RMSE, δ1).
Change = (method / reference − 1), paired bootstrap 95% CI. Reference = official default
(NF4, input 640 on NYU / native 1024 on DIODE, posterior sample seed 2025).

## 실험 폴더

폴더마다 `README.md`(무엇을 시험했고 결과가 어땠는지)와 `run.sh`(재현 명령)가 있습니다. 코드는 모두 이 폴더(`ours/mskim/`)에 있습니다.

| 폴더 | 결과 |
|---|---|
| `01_입력_크기_768_채택_후보` | NYU 오차 4.89% 감소, 시간 126% |
| `02_빠른_구현_채택_후보` | 768 입력의 시간 126% → 84%. 계획 목표 달성 |
| `03_반전_TTA_채택_후보` | NYU 7.78%, DIODE 실내 5.2% 감소, 시간 255%. 실외는 효과 없음 |
| `04_다중_해상도_앙상블_일부에서_이득` | NYU 9.17% 감소, 시간 약 600% |
| `05_실외_실패_분석_게이트_효과x` | 실외 실패 원인 확인. 게이트는 유의하지 않음 |
| `06_시드_앙상블_효과x` | 0.14% 감소 |
| `07_어려운_이미지_추가추론_효과x` | 무작위로 고른 것과 같음 |
| `08_입력_변형_앙상블_효과x` | 반전 TTA보다 확실히 낫지 않음 |
| `09_추론_설정_변경_효과x` | 학습 때 설정이 가장 좋음 |
| `10_가이던스_3종_효과x` | 나빠지거나 차이 없음 |
| `11_타일_고해상도_효과x` | 7~29% 나빠짐 |
| `12_토큰_병합_효과x` | 항상 더 나쁨 |
| `13_후처리_효과x` | 확실한 개선 없음 |
| `14_위치_인코딩_늘리기_채택_후보` | 640 입력 그대로 위치만 130%: NYU 3.61% 감소, 시간 101%. 계획 목표 달성 |
| `15_어텐션_온도_효과x` | NYU, DIODE 모두 유의한 차이 없음 |
| `16_1단계_체크포인트_섞기_일부에서_이득` | 2단계 + 1단계, 각각 반전(4번): NYU 10.88% 감소(가장 정확), DIODE 개선 없음 |
| `17_더_빠른_구현_채택_후보` | 768 입력 시간 90% → 61~62%, 정확도 그대로. NYU 새 채택안 |
| `99_최종_표` | 평가용 최종 표 |

재현 준비:

- 환경, 모델, NYUv2: [../README.md](../README.md) 1~2절.
- DIODE val: `cache/mskim/data/diode/{indoors,outdoor}` 에 둡니다.
- DIODE 선택용 100장 / 평가용 671장 목록: `splits/` (`env.sh`가 `cache/mskim/splits/`로 복사).
- 실행: `GPU=0 bash "ours/mskim/<폴더>/run.sh"`. 이미 돌린 실행은 `RUN_<이름>=<실행 폴더>`로 넘기면 다시 돌리지 않습니다.
- 평균 오차율 = AbsRel × 100, 시간은 Baseline(공식 설정) = 100%.

## Result

| Held-out test | Method | AbsRel | RMSE | Time vs official |
|---|---|---|---|---|
| NYU test 654 | 768 input | −4.89% [−5.92, −3.90] | −3.6% | 1.26x |
| NYU test 654 | **768 input + flip TTA** | **−7.78% [−8.94, −6.67]** | **−5.8%** | 2.55x (NF4) |
| NYU test 654 | 768 + 896, each + flip | −9.17% [−10.34, −8.04] | −5.8% | ≈6x |
| NYU test 654 | **768 input + faster implementation** (folder 17) | **−4.87% [−5.85, −3.90]** | — | **0.62x** (0.61x in the A/B) |
| NYU test 654 | 640 input, RoPE positions x1.3 (folder 14) | −3.61% [−4.83, −2.42] | — | 1.01x; 0.46x with the faster implementation |
| NYU test 654 | Stage 2 + Stage 1 checkpoints, each + flip (folder 16) | −10.88% [−12.19, −9.63] | — | ≈5.1x (estimate) |
| DIODE 671 (all) | native + flip TTA | −0.46% [−2.5, +1.7] | −0.2% | — |
| DIODE 281 indoor | native + flip TTA | −5.2% [−7.9, −2.5] | −1.8% | — |
| DIODE 390 outdoor | native + flip TTA | +0.9% [−1.6, +3.4] | −0.1% | — |
| DIODE 671 (all) | Stage 2 + Stage 1, each + flip (folder 16) | −2.4% [−5.8, +1.0] | — | — |

- Flip TTA = mean of the prediction and the prediction of the flipped input (flipped back,
  least-squares affine aligned).
- The gain holds indoors (NYU, DIODE indoor), not outdoors.
- Time: interleaved A/B, 50 NYU test images, shared GPU. Batching the two views gives no
  speed-up under NF4 (2.56x). Pre-dequantized NF4 + torch.compile: about 1.9x
  (estimate across two processes, not a direct A/B).
- The plan target (≥2% better at ≤5% more time) is met on NYU by 768 input + faster implementation
  (−4.87%, 0.61–0.62x) and by 640 input with RoPE positions x1.3 (−3.61%, 1.01x). Not on DIODE.
- Faster implementation = pre-dequantized NF4 + torch.compile + 2D VAE convolutions + cached timestep
  modulation + LoRA merged into the weights (folder 17).

## Why flip TTA fails outdoors (`outdoor_analysis.py`, `flip_gate.py`)

- One image carries the loss. DIODE index 330 (lens flare, backlight): native AbsRel 1.11,
  flipped view 2.04, average 2.24. Without it, outdoor goes from +3.9% to −0.2%.
- In these failures the two views predict different global layouts. View disagreement
  u = 0.31 vs a median of 0.03. Averaging two wrong layouts is worse than either one.
- Alignment is not the cause. Aligning only on valid or robust pixels changes nothing. Aligning
  each view to GT first (oracle) gives −1.3% outdoors.
- Outside the failures the gain is small. Outdoor view errors are more correlated
  (median 0.94 vs 0.90 indoors), and averaging cuts |log error| by 1.4% vs 4.4% indoors.
  Outdoor errors are mostly flip-invariant (shared by both views).
- Gate: average only if u ≤ τ, otherwise keep the native view. τ = 0.157, chosen on dev.
  DIODE outdoor goes from +3.9% to −0.2%, DIODE all from +1.8% to −1.3% (n.s.), NYU stays at −2.9%.
  Caveat: the dev sets contain no such failure, so τ only marks the top of the dev range.

## Selection protocol

Settings chosen on NYU train 100 + DIODE dev 100 (`cache/mskim/splits`), then run once on
NYU test 654 and DIODE val minus dev (671). Chosen rule: input long side = max(native, 768)
+ flip TTA.

## What was tried (dev sets)

| Approach (source) | Result | Verdict |
|---|---|---|
| Seed ensemble, 10 seeds | −0.14% | no gain (seed noise = bf16 rounding) |
| Input resolution (resolution bias) | NYU: 768 −8.8% vs 640; DIODE: native best, 1152 +4%, 1536 +11% | upscale only to 768 |
| Flip TTA (Marigold ensembling) | NYU −2.85%, DIODE dev −2.8% vs single | kept |
| Multi-scale ensemble | NYU −3.0% (768+896+1024); DIODE n.s. | not general |
| Shift TTA (4/8 px) | −1.6% at best, nothing on top of flip | dropped |
| Frequency merge (Miangoleh et al. CVPR 2021) | ±0.3% | gain of 768 is global structure, not detail |
| Tiled high resolution (MultiDiffusion / PatchFusion) | NYU +7 to +29%, DIODE +20% or worse | dropped |
| Timestep 0.3–0.7 (Lotus, D³-Predictor) | 0.499 (trained) best | dropped |
| Other prompt contexts 1–7, text-only prompt | within ±1.6% | dropped |
| Uncertainty-guided adaptive views | disagreement ~ error (ρ 0.40), not ~ gain (ρ 0.04): same as random | dropped |
| DiT bf16 / 8bit, VAE fp32, channel median | worse or n.s. | dropped |
| Token merging (ToMe) | always worse than plain 768 | dropped |
| NF4 pre-dequantization (+ compile) | bit-identical (+ compile ≈ same accuracy), 768: 0.84x of official | speed only |
| Photometric TTA views: gamma 0.7–1.4, gray, unsharp, contrast stretch (`explore4.py`) | single view: none better; gray/unsharp worse; in ensembles never better than flip alone | dropped |
| 4 corner crops (90%) + full view (Marigold-HR / PatchFusion style) | NYU −1.4% (5x), DIODE n.s.; with flip NYU −3.3%, DIODE n.s. | not general |
| Classifier-free guidance (null = one zero prompt token) | every scale worse (1.2: +2.5% / +3.3%) | dropped |
| Two DiT passes (midpoint / Heun, DepthFM-style) | +3% to +630% | dropped |
| Flip TTA averaged in latent space (one decode) | NYU −2.5% (sig.), DIODE −1.6% (n.s.), 1.85x | ≈ flip TTA |
| Latent input noise ensemble (σ 0.05) | n.s. alone and on top of flip | dropped |
| Guided filter, cubic calibration, resolution extrapolation (`posthoc.py`) | none significantly better | dropped |
| Step length z − k·v (k 0.90–1.10), LoRA strength 90–110% (`explore5.py`) | none better; k ≠ 1 and LoRA < 100% worse on NYU | dropped |
| Skip-layer guidance (SD3.5 SLG), autoguidance with a weaker LoRA (`explore6.py`) | n.s. or worse (autoguidance +2.8% to +26% on NYU) | dropped |
| Input blur (σ 0.5–1.5), reflect padding (16–96 px), width 88–125%, rotation ±3°/±5° | single view: none better; padding ≥ 32 px +3% to +57%; rotation worse | dropped |
| NYU white frame (fill / crop), input resize kernel (bicubic / bilinear) | n.s. | dropped |
| DIODE timestep 0.45–0.55 | n.s. (0.475: −1.5%) | dropped |
| Flip + padding-16 view (+ width-112% view), 3–4 passes | vs flip TTA: NYU −0.6% / −0.9% (n.s.), DIODE −1.1% (n.s.) / −1.5% [−3.0, −0.0] | test (`best_table2.py`): flip + pad16 vs flip TTA NYU −0.24% (n.s.), DIODE −1.9% (n.s.); not better than flip TTA |
| RoPE positions x1.1–1.5 on the 640 input, low-frequency-only, text offset (`explore7.py`) | NYU selection: x1.3 −5.4%; test −3.6% at 1.01x. DIODE (shrinking 1024): n.s. | adopted candidate (folder 14) |
| Attention temperature sqrt(log_T N) (Jin et al. 2023) (`explore7.py`) | n.s. on NYU and DIODE | dropped |
| Stage-1 checkpoint: output ensembles, weight interpolation / extrapolation (`explore8.py`) | 4 passes: NYU test −10.88% (−3.37% vs flip TTA); DIODE n.s.; weight mixing +6% to +126% | NYU only (folder 16) |
| 2D VAE convs, cached modulation, merged LoRA (`latency_ab4.py`, `fast_eval.py`) | 0.90x → 0.61x at the same accuracy | adopted (folder 17) |

## Code

| File | Purpose |
|---|---|
| `explore7.py` | RoPE position rescaling, text-position offset, attention temperature (folders 14, 15) |
| `explore8.py`, `stage_table.py`, `best_table3.py` | Stage-1 checkpoint: weight swap / interpolation, selection and test tables (folder 16) |
| `latency_ab4.py`, `fast_eval.py` | 2D VAE, cached modulation, merged LoRA: timing and NYU test accuracy (folder 17; `latency_ab2.py`, `latency_ab3.py` = earlier versions that crashed before timing) |
| `screen.py` | first screening (resolution, VAE/DiT precision, channels, ToMe) |
| `explore2.py` | timestep, prompt context, flip, tiles (`explore.py` = crashed original) |
| `explore3.py` | explore2 + shift TTA |
| `ensemble2.py` | offline aligned ensembles, frequency merge (`ensemble.py` = name-parsing bug) |
| `adaptive.py` | uncertainty-guided adaptive ensembling |
| `predequant.py`, `predeq_check.py`, `latency_ab.py` | NF4 pre-dequantization and its check / timing |
| `latency_flip.py`, `batch_check.py` | flip TTA timing; batched vs sequential accuracy |
| `analyze.py` | per-condition table for screen.py runs |

Runs: `results/runs/mskim/`. Logs: `logs/mskim/`.
