# Marigold V2 기본 셋업 최종 보고

기준일: 2026-12-01 (Asia/Seoul). 작업 폴더: `/home/shared/marigold-v2-baseline`.
**GPU 0에서 단일 이미지 파이프라인과 NYUv2 654장 전체 baseline을 완료했습니다. 2026-12-01 기준 전체 RNG stream parity는 진행 중입니다.** [첫 실행 결과](ours/hwjeong/first_run.md), 현재 작업 상태: `logs/hwjeong/job_status.txt`.

## 1. 재현 결과 표

AbsRel 및 δ1은 fraction 단위입니다. 논문값은 사람이 입력하도록 비워두었습니다.

| 데이터셋 | 공식 split n | 논문 AbsRel / δ1 | 재현 AbsRel / δ1 | 차이 | 상태 |
|---|---:|---|---|---|---|
| DIODE | 771 | 미입력 | — | — | 미실행 |
| ETH3D | 454 | 미입력 | — | — | 미실행 |
| KITTI | 697 | 미입력 | — | — | 미실행·다운로드 보류 |
| NYUv2 | 654 | 미입력 | 0.03589011 / 0.98002935 | 논문값 미입력 | 완료 |
| ScanNet | 800 | 미입력 | — | — | 미실행·약관/승인 필요 |

NYUv2 전체 평가를 완료해 [baseline.csv](results/baseline.csv)에 실측 수치를 기록했습니다. 논문값은 사람이 입력해야 하므로 차이 계산과 원인 조사는 대기합니다. [paper_reference.csv](results/paper_reference.csv)는 사람 입력용입니다.

## 2. 평가 프로토콜 요약

- 공식 커밋 `9926d93b0780de5f64bee20895b25a56a98ffbf8`, Log-stage2 checkpoint.
- ensemble=1, DiT forward=1, VAE bf16/DiT NF4 및 bf16 compute, batch size=1.
- 공식 기본 정렬은 log 공간 RANSAC, alignment seed=42. AbsRel 및 δ1/δ2/δ3를 이미지별 계산 후 평균.
- KITTI benchmark crop 및 Eigen mask, NYUv2 Eigen mask, DIODE gradient filter를 유지.
- ETH3D는 1008×672 추론 후 2048×1360 nearest 변환하여 채점.

각 항목의 파일·줄 번호, 유효 depth 범위, clipping, 계산식은 [protocol.md](protocol.md)에 정리했습니다.

## 3. 랜덤성 확인 결과

실제 모델·NYUv2 인덱스 103에서 같은 seed의 sample은 동일, 다른 seed의 sample은 다름, 다른 seed의 mean은 동일했습니다. 공식 원본 graph와 공통 API는 비트 단위 일치했습니다. global inference RNG와 RANSAC seed는 별개입니다.

이 결과는 한 이미지의 진단이며 전체 RNG stream parity는 별도 검사합니다. [randomness_check.md](randomness_check.md)를 참고하세요.

## 4. 변동성 측정 결과와 세 질문

1. seed 변동이 정확도에 영향을 줄 만큼 큰가? **본 측정 전 판단 보류.** 1장·3 seed 진단의 정렬 후 픽셀 std 평균은 0.001033m였습니다.
2. 단일 샘플/mean/10개 평균 중 무엇이 더 정확한가? **전체 비교는 대기.** 진단 1장의 AbsRel은 seed 2025=0.02448678, mean=0.02437362, 3개 평균=0.02456431입니다. 10개 평균은 미실행입니다.
3. temperature 변화가 변동과 정확도에 어떤 영향을 주는가? **sweep 미실행으로 판단 불가.**

데이터셋별 고정 50장, 동일 20장 temperature subset, 10개 seed, 5개 temperature를 config와 선택 manifest로 저장했습니다. 개별 예측·posterior 분산 cache, 통계 CSV, 실측 보고서를 생성하는 실행 코드를 준비했습니다. [variability_report.md](variability_report.md), [ours/README.md](ours/README.md).

## 5. 미해결 문제와 사람의 결정

- **환경**: pip 누락과 구버전 pip 문제를 환경 안에서만 보완해 설치 완료. Python 3.10.22 / torch 2.10.0+cu128. 공식 dependency pin 검사 및 pip check 통과. [env.txt](env.txt), [설치 이력](SETUP_STATUS.md).
- **검증 범위**: CPU 테스트 8개 통과. 공식 CLI와 합성 metric 비교 통과. 실제 모델 전체 baseline parity는 대기.
- **데이터 접근**: ScanNet은 약관/승인 필요. KITTI는 원 제공처 로그인 및 미러 조건 확인 필요. [접근 목록](dataset_access.md).
- **GPU 사용**: 사용자 승인에 따라 GPU 0에서 실행 중입니다. 첫 진단은 DiT 7회 호출과 평가·캐시 저장까지 완료했습니다.
- **논문 비교**: 사람이 표·단위를 확정해 값 입력 필요. 결과에 맞추기 위한 설정 변경 없음.

공식 소스와 모델 가중치는 수정하지 않았습니다. 모든 미실행 항목은 결과를 추정해 채우지 않았습니다.
