# Marigold V2의 추론 비용과 깊이 예측 정확도

AI50201 · Principles of Deep Learning · 2026년 가을

한 장의 RGB 이미지에서 깊이를 추정할 때 어떤 두 예측을 합쳐야 추가 계산만큼 오차가 줄어들까? Marigold V2의 VAE 샘플링, 입력 해상도, 좌우 반전, 체크포인트를 비교했다. **NYUv2에서는 두 예측을 합쳤을 때 AbsRel이 7.00% 감소했다. DIODE에서는 같은 접근의 개선을 확인하지 못했다.**

## 시작하기

저장소 루트에서 [main.py](main.py)를 실행한다. 최종 표는 저장된 1,325장의 점수와 GPU 시간 기록으로 다시 계산한다. CPU와 NumPy만 필요하다.

```bash
python -m pip install -r requirements.txt
python main.py evaluate
```

화면에 두 데이터셋의 정확도와 시간이 표시된다. 비교표 36행과 시간 통계가 기존 기록에 일치하는지 자동으로 확인한다. [결과표 바로 보기](results/README.md) · [노트북으로 실행](notebooks/colab_quickstart.ipynb)

## 실행 명령

`python main.py`로 전체 목록을 보고, 각 명령 뒤에 `--help`를 붙여 옵션을 확인할 수 있다.

| 목적 | 명령 | 필요한 자료 |
|---|---|---|
| 최종 표 재집계 | `python main.py evaluate` | 포함된 점수와 시간 기록 |
| 분할 중복·누락 및 파일 해시 확인 | `python main.py check` | 포함된 데이터 |
| 공식 소스 복원 | `python main.py setup` | Git과 [동봉한 번들](third_party/README.md) |
| 예측 맵에서 정답 대비 오차 재계산 | `python main.py rescore --archive ../marigold-v2-baseline --limit 2` | 원래 팀 저장소의 NPZ와 정답, 공식 평가 환경 |
| 공식 베이스라인 추론 | `python main.py infer baseline --datasets nyuv2` | 공식 실행 환경, GPU, 가중치, NYUv2 |

마지막 두 명령은 [환경 준비와 재현 절차](docs/reproduction.md)를 먼저 따른다. 프로젝트에는 가중치, 원본 데이터셋, 대용량 예측 캐시를 포함하지 않았다. 과거 가속 실험에서 사용한 메모리 내 LoRA 병합은 재집계나 재채점에서 실행하지 않는다.

## 결과는 어디에 있나

| 경로 | 내용 |
|---|---|
| [results/reference/](results/reference/) | 최종 비교 기준으로 보관하는 [CSV](results/reference/summary.csv)와 [JSON](results/reference/eval_results.json) |
| [results/studies/](results/studies/) | 이전 실험과 보조 분석 |
| `results/runs/` | 새로 실행할 때마다 생성되는 개별 디렉터리 |

## 코드는 어디부터 읽나

[실행 명령 연결](methods/commands.py) → [이미지별 점수 로딩과 시간 계산](methods/analysis/replay.py) → [정확도와 신뢰구간 계산](methods/analysis/summary.py)

- [코드 안내](methods/README.md) · [원래 번호로 실험 50개 찾기](docs/experiments.md)
- [데이터 분할과 단위](data/README.md) · [공식 평가 프로토콜](docs/protocol.md)
- [집계 설정](configs/evaluation.json) · [추론 설정](configs/experiment.json) · [복사 전후 경로와 해시](manifests/source_map.json)

CPU 검증은 `python -m unittest tests.test_submission -v`로 실행한다.
