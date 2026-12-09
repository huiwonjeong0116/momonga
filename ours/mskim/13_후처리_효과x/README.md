# 13 후처리 효과x

추론을 더 하지 않고 저장된 예측만 고친다(CPU): RGB를 기준으로 한 가이드 필터, 출력값의 3차 보정, 해상도 외삽.

## 결과

| 조건 | 결과 |
|---|---|
| 가이드 필터 | NYU +0.15%, DIODE +0.19% (가장 좋은 설정) |
| 3차 보정 | NYU −1.2%, DIODE −0.6%. 유의하지 않음 |
| 해상도 외삽 | NYU +0.5%, DIODE −0.9%. 유의하지 않음 |

판단: 확실히 나아지는 것이 없다.

## 재현

```bash
cd <저장소 루트>
GPU=0 bash "ours/mskim/13_후처리_효과x/run.sh"
```

실행 기록은 `results/runs/mskim/`, 로그는 `logs/mskim/`에 생깁니다. 준비물과 공통 설정: [../README.md](../README.md)

## 코드

`posthoc.py` (모두 `ours/mskim/`)
