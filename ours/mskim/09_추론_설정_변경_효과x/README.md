# 09 추론 설정 변경 효과x

한 번 추론의 설정만 바꾼다: DiT 타임스텝, 프롬프트 임베딩, 스텝 길이(z − k·v), LoRA 강도, 입력·출력 크기 조절 방식.

## 결과

| 조건 | 결과 |
|---|---|
| 타임스텝 0.3~0.7 (NYU), 0.45~0.55 (DIODE) | 학습 때 값 0.499가 가장 좋거나 차이 없음 |
| 프롬프트 임베딩 1~7번, 텍스트 전용 | ±1.6% 이내 |
| 스텝 길이 k 0.90~1.10 | 나아지지 않음. NYU에서 k ≠ 1은 나빠짐 |
| LoRA 강도 90~110% | 나아지지 않음. 100% 미만은 NYU에서 나빠짐 |
| 입력 크기 조절 bicubic / bilinear, 출력 안티앨리어싱 | 유의한 차이 없음 |

판단: 학습 때 쓴 설정이 가장 좋다.

## 재현

```bash
cd <저장소 루트>
GPU=0 bash "ours/mskim/09_추론_설정_변경_효과x/run.sh"
```

실행 기록은 `results/runs/mskim/`, 로그는 `logs/mskim/`에 생깁니다. 준비물과 공통 설정: [../README.md](../README.md)

## 코드

`explore2.py` (`_tT`, `_ctxK`, `_txt`), `explore4.py` (`_aa`), `explore5.py` (`_vsK`, `_loraK`, `_rsbic`, `_rsbil`), `explore6.py` (DIODE 타임스텝) (모두 `ours/mskim/`)
