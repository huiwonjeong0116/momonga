# 코드 안내

실행은 [main.py](../main.py)에서 시작한다. [commands.py](commands.py)가 명령을 실행 파일로 연결한다. 개별 연구 모듈에는 과거 실험의 캐시와 특정 실행 ID가 필요한 경우가 있어, 처음에는 아래 세 경로를 따른다.

| 명령 | 진입점 | 계산 코드 |
|---|---|---|
| `evaluate` | [scripts/evaluate.py](../scripts/evaluate.py) | [replay.py](analysis/replay.py)가 점수와 시간을 읽고 [summary.py](analysis/summary.py)가 대응 부트스트랩으로 신뢰구간을 계산한다. |
| `rescore` | [scripts/rescore.py](../scripts/rescore.py) | [rescore.py](analysis/rescore.py)가 NPZ와 정답을 읽고 [fast_full_score.py](analysis/fast_full_score.py)가 앙상블과 채점을 수행한다. |
| `infer` | [scripts/infer.py](../scripts/infer.py) | [cli.py](cli.py)가 [공식 실행](runtime.py)과 [변동성 실험](experiments.py)을 호출한다. |

Python에서 모델을 다룰 때는 [api.py](api.py)의 `DepthExperiment`가 공통 인터페이스다. `encode`는 posterior의 평균·분산과 인코딩을 제공하고, `predict`는 개별 예측을 반환한다. `evaluate`는 [공식 정렬과 지표](evaluation.py)를 사용한다.

## 연구 모듈 찾기

| 목적 | 위치 |
|---|---|
| 기본 추론과 앙상블 정렬 | [screen.py](inference/screen.py), [ensemble.py](inference/ensemble.py) |
| 입력 변형과 추론 조건 | [augmentation](inference/augmentation/), [variants](inference/variants/), [최종 조건 해석](inference/variants/explore9.py) |
| 가속과 처리 시간 | [acceleration](inference/acceleration/), [추론별 시간](inference/timing/), [두 추론의 시간](analysis/timing/) |
| 예측 결합과 후보 선택 | [fusion](inference/fusion/), [ensemble](analysis/ensemble/), [selection](analysis/selection/) |
| 오차 상관과 원인 분석 | [correlation](analysis/correlation/), [diagnostics](analysis/diagnostics/) |
| 실외 장면 분석 | [추론 정책](inference/outdoor/), [조명과 scan 분석](analysis/outdoor/) |
| 초기 실험과 과거 비교표 | [pilot](analysis/pilot/), [tables](inference/tables/), [comparisons](analysis/comparisons/) |

기존 실험 번호와 사용 파일은 [실험 색인](../docs/experiments.md)에 정리했다. 과거 코드의 `hwjeong`과 `mskim`은 원본 실행 기록의 소유자 경로다.
