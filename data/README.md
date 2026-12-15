# 데이터와 측정 단위

| 파일 | 내용 |
|---|---|
| `dev/nyuv2.csv` | NYUv2 train에서 조건을 고를 때 쓴 100장의 인덱스와 RGB 경로 |
| `test/nyuv2.csv` | NYUv2 test 654장의 인덱스와 RGB 경로 |
| `dev/diode_dev100.txt` | DIODE validation에서 개발에 사용한 100장의 원래 인덱스 |
| `test/diode_rest671.txt`, `test/diode.csv` | 남은 671장과 RGB 경로. 실내 281장, 실외 390장 |
| `test/per_image.csv` | 1,325장 × 6개 방법의 이미지별 점수 7,950행 |
| `test/*_latency.csv` | 이미지마다 official, single, pair를 각각 3회 측정한 11,925행 |

인덱스는 0부터 시작한다. NYUv2는 train과 test의 번호 체계가 달라 RGB 경로와 분할 이름을 확인한다. DIODE의 두 인덱스 집합은 겹치지 않고 합치면 0부터 770까지다. DIODE의 `test`는 이 프로젝트에서 보류한 validation 부분집합이다. 이 검사는 장면 단위 독립성을 보장하지 않는다.

## 점수 해석

- `per_image.csv`에서 `absrel`과 `delta1`은 비율이다. `ls`는 진단용 최소제곱 정렬 AbsRel이다. `first_mad`와 `second_mad`는 기본 구현과 가속 구현의 각 예측 간 평균 절대 차이다.
- `summary.csv`는 각 이미지의 점수를 같은 가중치로 평균해 백분율로 나타낸다. `off42`와 `ls`는 각각 공식 정렬과 진단용 정렬에서의 상대 오차 감소율이다. 계산식은 `100 × (1 − 방법의 평균 오차 / 비교 대상의 평균 오차)`다. `d1`은 δ1 차이로 단위는 퍼센트포인트다.
- 정확도 신뢰구간은 NYUv2 장면 또는 DIODE scan 단위의 대응 부트스트랩 5,000회로 계산한다. seed는 2025다. 시간 신뢰구간은 이미지 단위로 5,000회 재표집하며 seed는 0이다. 시간 원본은 초 단위이고 `ratio`는 분자 시간 평균을 분모 시간 평균으로 나눈 값이다.
- `plain`과 `fast`는 서로 다른 추론 구현이다. `fast pair lstsq`는 같은 두 예측에 대해 최소제곱 정렬의 수치 구현만 달리한 비교다. 실내·실외 행은 DIODE의 부분집합이므로 전체와 합산하지 않는다.
