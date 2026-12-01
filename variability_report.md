# 변동성 사전 측정

상태: **50장·10 seed 본 측정은 미실행 — NYUv2 전체 baseline 완료, parity 진행 중. GPU 0에서 1장·3 seed 진단은 완료했습니다.**

단일 이미지 진단에서 정렬 후 픽셀 표준편차 평균은 0.001033m, 상위 5% 평균은 0.003488m였습니다. 이 한 장의 posterior mean AbsRel은 0.02437362, seed 2025는 0.02448678, 3개 평균은 0.02456431입니다. [첫 실행 기록](ours/hwjeong/first_run.md) 참고. 이 수치는 본 측정이나 데이터셋 전체 결과를 대신하지 않습니다.

## 1. seed 변동이 정확도 차이를 만들 만큼 큰가?

전체 판단은 보류합니다. 1장 진단에서 변동과 정확도 차이는 관측했지만, 고정 50장·10 seed의 본 측정이 필요합니다.

## 2. 단일 샘플, posterior mean, 10개 평균 중 어느 쪽이 정확한가?

판단 불가. 세 방법의 실측 비교가 필요합니다. 단일 샘플 seed는 결과를 보기 전 2025로 고정했습니다. 10개 평균은 raw log 예측을 평균한 뒤 공식 방식으로 한 번 정렬합니다.

## 3. T=0,0.5,1,2,4에서 변동과 정확도는 어떻게 변하는가?

판단 불가. 동일 20장·동일 10개 seed의 sweep이 필요합니다. T가 커질수록 정확도가 좋아지거나 나빠진다는 결론을 미리 두지 않습니다.

## 준비된 실험 설계

- 데이터셋마다 50개 고정 인덱스: [manifests/selection.json](manifests/selection.json).
- 그 목록의 앞 20개가 temperature subset입니다.
- seed 10개: 2025–2034, population std(ddof=0).
- 이미지·temperature마다 pixel std의 평균·p95·상위 5% 평균, AbsRel/δ1의 seed 평균·std, mean 및 10개 평균 성능, posterior std 평균·최대를 기록합니다.
- 개별 raw/정렬 예측 및 posterior 평균·분산을 cache에 저장합니다.
- `variability` 명령은 같은 코드·환경·가중치의 공식 전체 RNG parity 통과 기록을 요구합니다.

현재 [results/variability.csv](results/variability.csv)의 값은 비어 있고 상태와 미실행 이유만 있습니다. `python -m ours.cli variability --datasets nyuv2`가 성공하면 이 보고서가 실측 수치로 갱신됩니다. 나머지 데이터셋은 해당 실행에 포함하지 않은 것으로 남습니다.
