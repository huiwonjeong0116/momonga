# 공통 인터페이스와 실행 안내

이 코드는 pretrained depth Log-stage2 전용입니다. 공식 package를 import하며 학습·가중치 저장 기능은 없습니다. 실제 모델을 이용한 추론·전체 parity는 아직 미실행입니다. CPU 검증 범위는 [설치 상태](../SETUP_STATUS.md)에 별도로 기록합니다.

## 1. 환경

```bash
cd /home/shared/marigold-v2-baseline
source ours/activate.sh
python -m ours.cli doctor
python -m pip check
python -m unittest discover -s tests -v
```

다른 서버의 최초 환경 구성: `bash ours/setup.sh`. 이미 Python만 생성됐고 pip가 없는 경우: `bash ours/setup.sh --resume-env`. 후자는 pip를 보충/갱신한 뒤 공식 버전의 torch·torchvision과 공식 pyproject 의존성을 설치합니다. 환경 외의 파일이나 공식 설정을 고치지 않습니다.

## 2. 모델·데이터 준비

먼저 다운로드 계획만 확인합니다.

```bash
python -m ours.cli download-models
python -m ours.cli download-data nyuv2
```

실제 준비 시 아래 명령을 실행합니다. 모델 다운로드는 고정한 공개 Hugging Face revision에서 depth 추론에 필요한 VAE·DiT·Log-stage2·prompt embedding만 받습니다. 공식 `scripts/download_assets.py --skip-datasets`의 모델 저장 위치를 그대로 사용하되, revision을 고정하고 불필요한 다른 modality 가중치를 제외했습니다. 모델 값이나 architecture를 바꾸는 작업은 없습니다.

```bash
python -m ours.cli download-models --execute
python -m ours.cli download-data nyuv2 --execute
python -m ours.cli index-assets
python -m ours.cli audit-data
```

DIODE·ETH3D는 같은 명령의 dataset 인수만 바꿉니다. KITTI·ScanNet은 [접근 조건](../dataset_access.md) 때문에 다운로드가 차단되어 있습니다. 사용자가 이미 준비한 데이터 위치는 `MARIGOLD_DEPTH_EVAL_DATASET_ROOT`로 지정할 수 있습니다. `audit-data` 출력의 모든 데이터셋이 complete여야 한다는 뜻은 아니지만, **선택한 데이터셋**의 split은 완전해야 합니다.

## 3. 공식 베이스라인과 일치 검증

GPU 사용 시간을 확보한 뒤 사용할 장치를 명시하세요. 아래의 GPU 번호는 예시입니다. 기본 배치 크기는 이미 1이므로 OOM이 발생하면 해상도나 정밀도를 임의로 낮추지 말고 로그를 보존하고 중단합니다.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m ours.cli baseline --datasets nyuv2
```

이 명령은 공식 `evaluation/depth/run_infer_and_eval.sh`를 수정 없이 호출합니다. `--datasets`를 생략하면 공식 5개 데이터셋 전체가 필요합니다. NYUv2만 실행한 결과는 NYUv2 전체 split의 베이스라인이며, 5개 전체 재현 완료로 표시하지 않습니다.

성공 후 출력된 `results/runs/baseline_<stamp>` 경로를 다음 명령에 넣습니다.

```bash
python -m ours.cli verify-parity results/runs/baseline_<stamp>
```

공식 전체 실행의 실제 설정·dataloader 순서·global RNG를 재생하고 encoder 노드만 `ours.adapters.PosteriorEncode(sample,T=1)`로 교체합니다. 모든 원본 `.npy`와 비트 단위로 비교합니다. 파일 수·shape·finite 여부도 검사합니다. 하나라도 다르면 실패로 기록하고 변동성 실험을 허용하지 않습니다. 원인 조사 없이 tolerance를 완화하지 않습니다.

이 검사는 인코더 교체 경로의 동등성을 확인합니다. 고수준 API가 매 이미지에 seed를 다시 설정하는 방식과 공식 baseline의 전체 RNG 흐름은 다릅니다. 따라서 모든 이미지에 `seeds=[2025]`를 넣은 API 결과를 baseline 파일에 단순 대응시키지 않습니다. 데이터셋 전처리와 모델을 포함한 실제 GPU 검증이 완료되기 전에는 재현 완료라고 주장하지 않습니다.

## 4. 랜덤성·변동성 실험

```bash
python -m ours.cli select
python -m ours.cli randomness --datasets nyuv2
python -m ours.cli variability --datasets nyuv2
```

설정 파일 [experiment.json](../configs/experiment.json)이 seed·temperature·선택 규칙의 원본입니다. `variability`는 이미지 50장×seed 10개, 이미지마다 posterior mean 1회, 동일 20장의 T=0,0.5,1,2,4 sweep을 수행합니다. T=1은 50장 실행 결과 중 20장 부분집합을 사용합니다. 결과를 확인한 후 설정을 바꾸어 좋은 샘플을 고르지 않습니다.

같은 코드·패키지·가중치·데이터셋을 대상으로 한 `verify-parity` 통과 기록이 없으면 `variability`가 중단됩니다. 새 코드나 환경에서 과거의 parity 통과 기록을 재사용하지 않습니다.

## 5. Python API

```python
from pathlib import Path
from ours.api import DepthExperiment
from ours.common import new_run

run = new_run("team_experiment", {"dataset": "nyuv2", "seeds": [2025, 2026]})
api = DepthExperiment(dataset="nyuv2", run_dir=run)
image = Path("assets/datasets/marigold_depth_eval/nyuv2/<RGB 경로>")

encoding = api.encode(image, mode="sample", temperature=1, seed=2025)
predictions = api.predict(image, n_samples=2, seeds=[2025, 2026],
                          encode_mode="sample", temperature=1)
# gt: metric depth [H,W], mask: 공식 dataset loader의 valid_mask_raw
result = api.evaluate(predictions[0], gt, mask)
print(result.metrics)
```

| 함수 | 반환값/규칙 |
|---|---|
| `encode(image, mode, temperature, seed)` | dict: `latent`(정규화된 device tensor), `posterior_mean`, `posterior_variance`, `normalized_posterior_mean`, `normalized_posterior_variance`(CPU float32 tensors). 통계는 원 posterior 기준 |
| `predict(image, n_samples, seeds, encode_mode, temperature)` | 개별 `[H,W]` float32 NumPy raw affine log-depth 예측의 list. 내부에서 ensemble하지 않음 |
| `evaluate(pred, gt, mask)` | `EvaluationResult`: `metrics`, `aligned_depth`(m), 최종 `gt`·`mask`, RANSAC `scale`·`shift` |

데이터셋을 API 인스턴스에 결합한 이유는 GT mask·ETH3D resize·DIODE gradient 처리를 정확히 구분하기 위해서입니다. `evaluate()`에 넣을 기본 mask는 반드시 공식 dataset loader에서 가져옵니다. KITTI crop/NYU Eigen mask를 생략한 임의의 all-true mask는 공식 평가가 아닙니다. `ours.experiments.load_gt_dataset()`이 이 loader를 만듭니다.

image는 RGB **파일 경로** 또는 이미 공식 전처리를 적용한 `[1,3,H,W]` tensor입니다. tensor는 자동으로 crop/resize하지 않습니다. 파일 경로 사용을 권장합니다. 한 프로세스에 모델은 하나만 생성하며 dataset 변경은 같은 인스턴스의 `dataset` 필드로 가능합니다. 공식 registry와 RANSAC 객체를 공유하므로 멀티스레드 호출은 지원하지 않습니다.

`mode='mean'`은 temperature와 무관하게 μ를 반환합니다. sample 모드에서 T=0도 μ입니다. T=1은 공식 `.sample()`을 그대로 호출합니다. seed는 각 호출의 Python/NumPy/Torch/CUDA RNG를 격리하고 호출 후 원상 복원합니다. `seed=None`은 전역 RNG 흐름 유지용이며 일반 실험에서는 명시적 정수 seed를 사용합니다.

## 6. 시간·모델 평가 횟수

각 API 호출은 `calls.jsonl`에 operation, seconds, settings, status, nesting, counts를 남깁니다. `counts`는 `vae_encode`, `dit`, `vae_decode`를 분리하며 `nfe=dit`입니다. CUDA synchronize를 실행해 비동기 호출 시간을 잘못 측정하지 않습니다.

`predict`는 자식 `encode`의 시간을 포함합니다. 시간·횟수를 합산할 때 `nesting=1`인 행만 사용하세요. 최초 모델 로드/quantization은 `load_model` 별도 행입니다. cache 압축·파일 쓰기와 metric alignment 시간은 추론 시간과 구분됩니다. 각 추론의 posterior CPU 복사 비용은 API 추론 시간에 포함됩니다. 공식 baseline의 wall time은 전체 런처 시간이며 GPU kernel latency와 다릅니다. cold-start와 다른 GPU 작업의 간섭을 보고해야 합니다.

## 7. 결과와 캐시

실행마다 `results/runs/<kind>_<stamp>/run.json`에 명령·설정·공식 커밋·로컬 소스 해시·split 해시·모델 manifest 해시·패키지 목록을 저장합니다. 환경/GPU는 `environment.json`, 실행 당시 코드는 `source/ours/`, 설정 및 모델 목록은 별도 snapshot으로 남습니다. `api_model_config.yaml`, `calls.jsonl`, `seed_metrics.csv`, `variability.csv`도 실행 폴더에 남습니다. 변동성 실험의 입력 RGB/GT/mask 파일 해시는 이미지별 cache metadata에 저장합니다.

`cache/<run>/<dataset>/<index>/` 구조와 각 배열의 단위는 [cache/README.md](../cache/README.md)에 설명되어 있습니다. 중단된 실행은 `status.json`에 실패와 완료된 행 수를 기록합니다. 자동 resume는 구현하지 않았습니다. 재실행은 새 run 폴더에 기록하므로 기존 개별 예측을 덮어쓰지 않습니다.

## 8. 논문 비교

사람이 `results/paper_reference.csv`의 `absrel`, `delta1`, `source_table`을 채웁니다. 값은 fraction 단위입니다. 에이전트는 이 값을 입력하지 않습니다.

```bash
python -m ours.cli compare-paper results/runs/baseline_<stamp>
```

차이 = 재현값 − 논문값. `abs(AbsRel 차이)>0.005`면 `investigation.md`에 전처리 → 해상도 → 정렬 → 정밀도 → ensemble 순서의 조사 항목을 생성합니다. 체크리스트 생성 자체는 원인 조사를 완료했다는 뜻이 아닙니다. 실제 논문값과 실측값이 들어온 후 로그를 대조해 사람이 원인과 근거를 작성해야 합니다.
