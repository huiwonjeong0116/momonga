# 11 타일 고해상도 효과x

입력을 크게 키운 뒤 겹치는 768×576 타일로 나눠 추론하고, 각 타일을 전체 이미지 예측에 맞춰 이어 붙인다 (MultiDiffusion / PatchFusion 방식).

## 결과

| 조건 | 결과 |
|---|---|
| NYU 선택용 100장 | 7~29% 나빠짐 |
| DIODE 선택용 100장 | 20% 이상 나빠짐 |

판단: 타일은 전체 장면의 맥락을 잃는다.

## 재현

```bash
cd <저장소 루트>
GPU=0 bash "ours/mskim/11_타일_고해상도_효과x/run.sh"
```

실행 기록은 `results/runs/mskim/`, 로그는 `logs/mskim/`에 생깁니다. 준비물과 공통 설정: [../README.md](../README.md)

## 코드

`explore2.py` (`tileS_GYxGX`) (모두 `ours/mskim/`)
