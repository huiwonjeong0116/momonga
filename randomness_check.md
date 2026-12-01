# 랜덤성 확인

상태: **2026-12-01 GPU 0, 실제 모델·NYUv2 고정 이미지 1장 검사 통과. 전체 baseline parity는 실행 중입니다.**

| 검사 | 실제 모델 결과 |
|---|---|
| sample/T=1, 같은 seed 두 번 | 비트 단위 동일 (2025 반복) |
| sample/T=1, 다른 seed | 다름 (2025 vs 2026) |
| mean, 다른 seed | 비트 단위 동일 (2025 vs 2026) |
| 공식 baseline과 sample/T=1 encoder의 전체 예측 일치 | 미실행 |

공식 원본 graph와 공통 API도 동일 seed에서 비트 단위 일치했습니다(최대 절대 차이 0). 실행 ID는 `smoke_20261201T135846.516559Z`, split 인덱스는 103입니다. [첫 실행 기록](ours/hwjeong/first_run.md)에 수치와 캐시 경로를 정리했습니다. 전체 데이터의 RNG stream parity와 구분합니다.

후속 실행: `python -m ours.cli randomness --datasets nyuv2`. 각 데이터셋의 고정 선택 첫 이미지를 사용하고 `array_equal`, 최대/평균 절대 차이를 보고합니다. mean seed 일치는 검사한 조건에서 VAE 샘플링 가설을 지지하는 근거이며 모든 실행 환경에서의 증명은 아닙니다.
