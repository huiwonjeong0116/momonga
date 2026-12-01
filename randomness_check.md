# 랜덤성 확인

상태: **미실행 — 실제 모델 가중치·평가 데이터를 준비하지 않았고 GPU 추론을 시작하지 않았습니다.**

| 검사 | 실제 모델 결과 |
|---|---|
| sample/T=1, 같은 seed 두 번 | 미실행 |
| sample/T=1, 다른 seed | 미실행 |
| mean, 다른 seed | 미실행 |
| 공식 baseline과 sample/T=1 encoder의 전체 예측 일치 | 미실행 |

테스트용 합성 posterior에서 RNG 복원, 같은 seed, 다른 seed, mean 및 temperature 동작을 검증했습니다. 이는 실제 VAE/DiT와 GPU 커널의 결정성 검증 결과가 아닙니다. 상세 로그와 실행 명령은 [설치 상태](SETUP_STATUS.md) 및 [실행 안내](ours/README.md)에 있습니다.

후속 실행: `python -m ours.cli randomness --datasets nyuv2`. 각 데이터셋의 고정 선택 첫 이미지를 사용하고 `array_equal`, 최대/평균 절대 차이를 보고합니다. mean seed 일치는 검사한 조건에서 VAE 샘플링 가설을 지지하는 근거이며 모든 실행 환경에서의 증명은 아닙니다.
