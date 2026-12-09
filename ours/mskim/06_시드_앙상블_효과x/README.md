# 06 시드 앙상블 효과x

원래 계획. 입력은 그대로 두고 VAE 인코딩의 무작위 시드만 바꿔 10번 추론해 평균한다. 팀 공통 코드의 변동성 실험으로 측정했다.

## 결과

| 조건 | 결과 |
|---|---|
| NYU 50장, 시드 1개 (2025) | AbsRel 0.033109 |
| 시드 10개 평균 | AbsRel 0.033062 (0.14% 감소) |
| 평균 인코딩 1번 | AbsRel 0.033049 (가장 낮음) |
| 시드 간 AbsRel 표준편차 | 0.00019. bf16 반올림 수준 |

판단: 시드를 바꿔도 예측이 거의 같다. 시간만 10배 든다.

## 재현

```bash
cd <저장소 루트>
GPU=0 bash "ours/mskim/06_시드_앙상블_효과x/run.sh"
```

실행 기록은 `results/runs/mskim/`, 로그는 `logs/mskim/`에 생깁니다. 준비물과 공통 설정: [../README.md](../README.md)

## 코드

공통 코드 `ours/cli.py variability` (이 폴더에는 전용 코드 없음). 결과: 저장소 루트의 `variability_report.md` (모두 `ours/mskim/`)
