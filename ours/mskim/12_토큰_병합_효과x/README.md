# 12 토큰 병합 효과x

768 입력의 시간을 줄이려고 DiT 블록에서 비슷한 이미지 토큰을 합친다 (ToMe). 합치는 비율 25/50/70%, 적용 블록 범위를 바꿔 봄.

## 결과

| 조건 | 결과 |
|---|---|
| NYU 선택용 100장 | 모든 설정이 그냥 768 입력보다 나쁨 |

판단: 속도는 `02_빠른_구현_채택_후보`로 해결.

## 재현

```bash
cd <저장소 루트>
GPU=0 bash "ours/mskim/12_토큰_병합_효과x/run.sh"
```

실행 기록은 `results/runs/mskim/`, 로그는 `logs/mskim/`에 생깁니다. 준비물과 공통 설정: [../README.md](../README.md)

## 코드

`tome.py`, `screen.py` (`resL_tomeP_SPAN`) (모두 `ours/mskim/`)
