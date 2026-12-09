# 10 가이던스 3종 효과x

DiT를 한 번 더 통과시켜 예측을 밀어 주는 방법들: 분류기 없는 가이던스(CFG, null = 0 토큰 프롬프트), 스킵 레이어 가이던스(SD3.5 SLG), 오토가이던스(약한 LoRA를 약한 모델로 사용), DiT 두 번 통과(중간점 / Heun).

## 결과

| 조건 | 결과 |
|---|---|
| CFG 0.7~3.0 | 모든 값에서 나빠짐 (1.2: NYU 2.5%, DIODE 3.3% 증가) |
| 스킵 레이어 가이던스 (블록 8–10, 20–22, 40–42) | 유의하지 않거나 나빠짐 (20–22, 0.5: NYU 5.1% 증가) |
| 오토가이던스 | NYU 2.8~26% 증가 |
| 중간점 / Heun (DepthFM 방식) | 3~630% 증가 |

판단: 한 스텝으로 학습된 모델이라 가이던스가 도움이 되지 않는다.

## 재현

```bash
cd <저장소 루트>
GPU=0 bash "ours/mskim/10_가이던스_3종_효과x/run.sh"
```

실행 기록은 `results/runs/mskim/`, 로그는 `logs/mskim/`에 생깁니다. 준비물과 공통 설정: [../README.md](../README.md)

## 코드

`explore4.py` (`_cfgW`, `_midT`, `_heunT`), `explore5.py` (`_slgA-B-W`), `explore6.py` (`_agS-W`) (모두 `ours/mskim/`)
