# 02 빠른 구현 채택 후보

모델은 그대로 두고 실행 방식만 바꾼다. 4비트(NF4) 가중치를 추론 전에 한 번만 풀어 두고(`predeq`), DiT forward를 `torch.compile`한다(`predeqc`).

## 결과

| 조건 | 결과 |
|---|---|
| 가중치 미리 풀기 | 블록 출력까지 비트 단위로 같음 |
| + torch.compile, NYU 평가용 654장 768 입력 | 평균 오차율 3.41% → 3.42% |
| 시간 (NYU 평가용 50장, 번갈아 측정) | Baseline 100%, 768 입력 126%, 768 입력 + 빠른 구현 84% (95% CI 76~90) |
| 계획 목표 (오차 2% 이상 감소, 시간 105% 이하) | 768 입력 + 빠른 구현: 4.71% 감소, 84%. 달성 |

판단: 768 입력과 함께 쓰면 Baseline보다 빠르면서 정확하다. 목표를 달성한 유일한 설정.

더 빠른 버전(VAE 2D, 시간 조절 층 미리 계산, LoRA 합치기, 시간 61~62%): `17_더_빠른_구현_채택_후보`.

## 재현

```bash
cd <저장소 루트>
GPU=0 bash "ours/mskim/02_빠른_구현_채택_후보/run.sh"
```

실행 기록은 `results/runs/mskim/`, 로그는 `logs/mskim/`에 생깁니다. 준비물과 공통 설정: [../README.md](../README.md)

## 코드

`predequant.py`, `predeq_check.py`, `latency_ab.py`, `screen.py` (`--quant predeqc`) (모두 `ours/mskim/`)
