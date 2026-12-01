# 첫 GPU 파이프라인 실행 결과

2026-12-01 23:00 KST 기준. GPU 0, 실제 공개 모델과 NYUv2 데이터로 입력 → VAE 인코딩 → DiT 추론 → 공식 정렬·평가 → 캐시 저장을 완료했습니다.

이 결과는 **고정 이미지 한 장의 진단 결과**입니다. 654장 baseline이나 50장·10 seed 변동성 결과로 사용하지 않습니다.

- 실행: `python -m ours.hwjeong.run smoke`
- 실행 ID: `smoke_20261201T135846.516559Z`
- 이미지: NYUv2 split 인덱스 103, `test/kitchen_0015/rgb_0250.png`
- 입력: 640×480, 유효 평가 픽셀 184,235개.
- seed: 2025, 2026, 2027. sample temperature=1.
- 공식 커밋: `9926d93b0780de5f64bee20895b25a56a98ffbf8`.
- 모델·패키지·소스 해시: 해당 실행 폴더의 `run.json`, `assets.json`, `environment.json`, `source/`.

## 검증

| 검사 | 결과 |
|---|---|
| 공식 원본 graph vs 공통 API, seed 2025 | 비트 단위 일치, 최대 절대 차이 0 |
| sample/T=1, seed 2025 반복 | 동일 |
| sample/T=1, seed 2025 vs 2026 | 다름 |
| posterior mean, seed 2025 vs 2026 | 동일 |

검사한 이미지·환경에서는 VAE 샘플링이 예측 변동의 원인이라는 가설과 부합합니다. 모든 데이터와 환경에 대한 증명은 아닙니다. 공식 전체 RNG stream parity는 별도 단계입니다.

## 한 장에서 측정한 정확도

AbsRel은 낮을수록, δ1은 높을수록 좋습니다. δ1은 fraction입니다.

| 방법 | AbsRel | δ1 |
|---|---:|---:|
| sample, seed 2025 | 0.02448678 | 0.99541348 |
| sample, seed 2026 | 0.02460846 | 0.99544060 |
| sample, seed 2027 | 0.02462934 | 0.99542433 |
| posterior mean | 0.02437362 | 0.99547315 |
| 3개 raw log 예측 평균 후 정렬 | 0.02456431 | 0.99545145 |

정렬 후 픽셀 표준편차의 평균은 0.001033m, p95는 0.002834m, 상위 5% 평균은 0.003488m입니다. 이 이미지에서는 posterior mean이 가장 좋았지만, 표본 한 장으로 전체 성능 우위를 판단할 수 없습니다. 10개 평균과 temperature sweep은 아직 미실행입니다.

모델 로딩 26.018초, sample 3개 추론 2.550초, 전체 진단 36.071초를 측정했습니다. 공식 원본 1회와 API 6회를 합쳐 DiT 호출은 7회입니다. 공유 GPU에서 측정했으므로 독점 GPU의 처리량으로 해석하지 않습니다. 호출별 원본 기록은 `calls.jsonl`, 공식 호출은 `official_timing.json`입니다.

## 팀원이 재사용할 파일

- 결과: `results/runs/hwjeong/smoke_20261201T135846.516559Z/`
- 예측·posterior 평균/분산: `cache/hwjeong/smoke_20261201T135846.516559Z/`
- 코드와 실행법: [README.md](README.md).

후속 업데이트(2026-12-01): `baseline_20261201T135926.614811Z`의 NYUv2 654장 전체 baseline을 완료했습니다. AbsRel=0.03589011428575815, δ1=0.9800293507561406이며 전체 실행 시간은 562.050초입니다. 논문값은 미입력 상태입니다. 현재 `parity_20261201T140850.541690Z`로 전체 RNG stream parity를 실행 중이며, 통과하면 50장×10 seed 및 20장 temperature sweep 순서로 진행합니다. 실패 시 자동 중단하며 현재 상태는 `logs/hwjeong/job_status.txt`를 확인합니다.
