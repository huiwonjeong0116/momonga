# 99 최종 표

평가용 이미지(NYU 654장, DIODE 671장과 그 실내 281장 / 실외 390장)의 최종 표를 저장된 예측으로 만든다(GPU 불필요).

## 결과

| 조건 | 결과 |
|---|---|
| NYU, Baseline | 평균 오차율 3.59%, δ1 98.01%, 시간 100% |
| NYU, 768 입력 + 빠른 구현 | 3.42%, 98.04%, 4.71% 감소, 84% |
| NYU, 768 입력 + 반전 TTA | 3.31%, 98.04%, 7.78% 감소, 255% |
| NYU, 768·896 각각 + 반전 TTA | 3.26%, 98.08%, 9.17% 감소, 약 600% |
| DIODE 실내, 반전 TTA | 2.86% → 2.71%, 5.2% 감소 |
| DIODE 실외, 반전 TTA | 7.23% → 7.29%, 0.9% 증가 |
| DIODE 전체, 반전 TTA | 5.40% → 5.37%, 0.5% 감소 (유의하지 않음) |

판단: 목표 달성은 NYU의 768 입력 + 빠른 구현 하나. 실외와 DIODE 전체에서는 확실히 나은 방법이 없다.

## 재현

```bash
cd <저장소 루트>
GPU=0 bash "ours/mskim/99_최종_표/run.sh"
```

실행 기록은 `results/runs/mskim/`, 로그는 `logs/mskim/`에 생깁니다. 준비물과 공통 설정: [../README.md](../README.md)

## 코드

`best_table.py`, `best_table2.py`, `flip_gate.py` (모두 `ours/mskim/`)

## 주의

`flip_gate.py`, `best_table.py`, `best_table2.py`는 aga01의 실행 폴더 이름과 경로(`/home/shared/marigold-v2-baseline/results/runs/mskim/...`)가 코드에 적혀 있습니다. aga01에서는 그대로 실행됩니다. 다른 곳에서는 파일 위쪽의 실행 폴더 이름을 자신의 것으로 바꾼 복사본이 필요합니다.
