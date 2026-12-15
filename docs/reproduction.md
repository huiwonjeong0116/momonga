# 실행 안내와 검증 범위

모든 명령은 `main.py`가 있는 저장소 루트에서 실행한다. PyTorch를 설치하기 전에 [CPU 집계](../README.md)부터 확인할 수 있다.

## 1. 어떤 절차가 필요한가

| 목적 | 진입점 | 필요한 입력 |
|---|---|---|
| 최종 수치와 신뢰구간 확인 | `python main.py evaluate` | 포함된 이미지별 점수와 시간 기록 |
| 정렬, 앙상블, 정답 대비 오차 재계산 | `python main.py rescore` | 공식 코드와 라이브러리, 원래 예측 NPZ, 정답 데이터 |
| 새로 모델 실행 | `python main.py infer` | 공식 코드, 가중치, 해당 데이터셋, GPU |

집계 명령은 [기존 채점 모듈에서 분리한 summarize](../methods/analysis/summary.py)를 직접 호출한다. 입력을 한 데이터셋으로 제한하려면 `configs/evaluation.json`을 복사해 `datasets`를 `["nyuv2"]` 또는 `["diode"]`로 바꾸고 해당 파일을 `--config`로 지정한다. 기본 검증은 두 데이터셋 전체에 대해 수행한다.

## 2. 공식 코드와 환경 준비

재채점과 모델 실행에만 필요하다. 기존 실험 환경은 Linux, Python 3.10.22, PyTorch 2.10.0+cu128, CUDA 12.8이다. 공식 코드와 팀 코드의 설치 위치가 섞이지 않도록 별도 환경을 권장한다.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python main.py setup
python -m pip install -r requirements-gpu.txt
python -m pip install --no-deps -e third_party/marigold-v2 -e .
python -m pip check
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
```

`python main.py setup`은 [동봉된 Marigold V2](../third_party/README.md)를 로컬에 복원한다. Git이 필요하다. Python 패키지와 가중치는 별도로 준비한다. 이미 공식 체크아웃이 있으면 커밋과 추적 파일 변경 여부만 확인한다.

## 3. 기존 NPZ에서 시작하는 CPU 재채점

원래 실험 자료가 있는 경로를 `--archive`에 지정한다. 아래는 같은 상위 폴더에 원본 저장소가 있을 때 각 평가셋의 앞 2장씩 채점하는 예시다.

```bash
CUDA_VISIBLE_DEVICES="" python main.py rescore --archive ../marigold-v2-baseline --limit 2
```

- `--archive`는 원래 `results/runs/`를 담고 있는 프로젝트 루트다. 실행 ID와 순서는 [원본 기록](../results/reference/run.json)의 `plain_runs`와 `fast_runs`를 따른다. `{PROJECT_ROOT}`는 이 경로를 가리킨다.
- 기본 정답 경로는 해당 루트의 `assets/datasets/marigold_depth_eval/nyuv2`와 `cache/mskim/data/diode`다. 경로가 다르면 각각 데이터셋 폴더의 상위 경로를 `--nyuv2-data`, `--diode-data`로 지정한다.
- `--limit`을 생략하면 1,325장 전체를 순차 재채점한다. 원래의 여섯 조건을 계산하고 기존 행과 대조한다. 전체 실행일 때만 최종 표까지 비교한다. 출력은 현재 프로젝트의 `results/runs/submission/rescore_*/`에 생긴다.
- 배포본에는 대용량 NPZ와 정답이 없다. 이 경로가 없어도 저장된 점수를 재집계할 수 있다.

## 4. 공식 베이스라인과 변동성 측정

[데이터 접근 기록](dataset_access.md)과 [프로토콜](protocol.md)을 먼저 확인한다. 데이터 접근 문서의 준비 상태는 초기 환경 구축 당시 기록이다. 가중치는 `assets/checkpoints/`, 데이터는 `assets/datasets/marigold_depth_eval/`에 둔다. 다른 경로에서는 `DEPTH_ASSETS_DIR`와 `MARIGOLD_DEPTH_EVAL_DATASET_ROOT`를 지정한다.

```bash
python main.py infer doctor
python main.py infer audit-data
python main.py infer index-assets
python main.py infer baseline --datasets nyuv2
```

GPU를 배정받아 실행한다. 베이스라인이 성공하면 출력된 실행 디렉터리를 다음 예시의 `BASELINE_RUN`에 넣는다.

```bash
BASELINE_RUN=results/runs/baseline_실제실행ID
python main.py infer verify-parity "$BASELINE_RUN"
python main.py infer select
python main.py infer randomness --datasets nyuv2
python main.py infer variability --datasets nyuv2
```

`verify-parity`는 공식 RNG 순서로 인코더를 재생해 원래 예측과 비트 단위로 비교한다. 이 검증을 통과한 환경에서만 변동성 실험을 진행한다. [기본 설정](../configs/experiment.json)에 이미지 50장, seed 10개와 온도 실험의 하위 집합 20장이 정의돼 있다. `--datasets diode`는 공식 validation 771장을 사용한다. 최종 표에서 개발용을 제외한 671장과 범위가 다르다.

## 5. 결과 파일과 이관 검증

- [초기 공식 실험](../results/studies/initial/)은 전체 실행의 RNG 순서를 사용했다. 최종 표의 이미지별 고정 seed 기준과 구분한다. 논문값은 사람이 입력할 수 있도록 `configs/paper_reference.csv`를 유지했다.
- [기본 구현 유의성](../results/studies/final_significance/)과 [동일 추론 횟수 비교](../results/studies/equal_pass/), [선택셋 분석](../results/studies/two_number_law/)과 [평가셋 분석](../results/studies/eval_law/)도 보존했다. NYUv2와 DIODE의 원래 시간 측정 기록은 `results/reference/<dataset>/status.json`에 있다.
- [변경 내역](../manifests/source_map.json)에 복사 당시 Git HEAD와 각 파일의 원래 경로 및 복사 전후 해시를 기록했다. Git에 아직 올라가지 않은 실험도 포함하므로 개별 파일의 해시를 함께 본다. 과거 실행 메타데이터의 서버 절대경로는 프로젝트 기준으로 바꿨다.
- **검증 완료** · 전체 7,950개 점수에서 생성한 36행이 원본 CSV와 바이트 단위로 일치했다. 평균 시간, 세 가지 시간 비율과 그 95% 신뢰구간도 일치했다. 별도 복사본에서 예측 맵 4장을 재채점해 24개 행의 모든 필드를 대조했다.
- **미실행** · 1,325장 전체 NPZ 재채점과 새 GPU 추론은 코드 이관 범위에서 제외했다. 서버에 설치된 기존 환경을 사용했고, 빈 환경에서 패키지를 다시 다운로드하는 과정은 검증하지 않았다.
