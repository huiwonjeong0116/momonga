# Marigold V2 기본 셋업 최종 보고

기준일: 2026-12-01 (Asia/Seoul). 작업 폴더: `/home/shared/marigold-v2-baseline`.
**환경·코드·프로토콜·재실행 구조를 준비했습니다. 실제 모델 기반의 연구 실험은 아직 실행하지 않았습니다.**

## 1. 재현 결과 표

AbsRel 및 δ1은 fraction 단위입니다. 논문값은 사람이 입력하도록 비워두었습니다.

| 데이터셋 | 공식 split n | 논문 AbsRel / δ1 | 재현 AbsRel / δ1 | 차이 | 상태 |
|---|---:|---|---|---|---|
| DIODE | 771 | 미입력 | — | — | 미실행 |
| ETH3D | 454 | 미입력 | — | — | 미실행 |
| KITTI | 697 | 미입력 | — | — | 미실행·다운로드 보류 |
| NYUv2 | 654 | 미입력 | — | — | 미실행 |
| ScanNet | 800 | 미입력 | — | — | 미실행·약관/승인 필요 |

실제 모델·데이터를 준비하지 않았으므로 수치 차이와 `AbsRel>0.005` 원인 조사는 수행할 수 없습니다. [baseline.csv](results/baseline.csv)에 미실행 이유, [paper_reference.csv](results/paper_reference.csv)에 사람 입력란을 마련했습니다.

## 2. 평가 프로토콜 요약

- 공식 커밋 `9926d93b0780de5f64bee20895b25a56a98ffbf8`, Log-stage2 checkpoint.
- ensemble=1, DiT forward=1, VAE bf16/DiT NF4 및 bf16 compute, batch size=1.
- 공식 기본 정렬은 log 공간 RANSAC, alignment seed=42. AbsRel 및 δ1/δ2/δ3를 이미지별 계산 후 평균.
- KITTI benchmark crop 및 Eigen mask, NYUv2 Eigen mask, DIODE gradient filter를 유지.
- ETH3D는 1008×672 추론 후 2048×1360 nearest 변환하여 채점.

각 항목의 파일·줄 번호, 유효 depth 범위, clipping, 계산식은 [protocol.md](protocol.md)에 정리했습니다.

## 3. 랜덤성 확인 결과

실제 모델의 같은 seed/다른 seed/mean 결과는 미실행입니다. 코드에서 VAE posterior.sample이 기본 추론의 명시적 noise 지점임을 확인했습니다. global inference RNG와 RANSAC seed는 별개입니다.

CPU 합성 검증에서 seed/temperature 동작과 공식 encoder의 sample/T=1 일치를 확인했습니다. **실제 pretrained VAE·DiT·GPU 재현을 검증한 결과는 아닙니다.** [randomness_check.md](randomness_check.md)를 참고하세요.

## 4. 변동성 측정 결과와 세 질문

1. seed 변동이 정확도에 영향을 줄 만큼 큰가? **미측정으로 판단 불가.**
2. 단일 샘플/mean/10개 평균 중 무엇이 더 정확한가? **미측정으로 판단 불가.**
3. temperature 변화가 변동과 정확도에 어떤 영향을 주는가? **미측정으로 판단 불가.**

데이터셋별 고정 50장, 동일 20장 temperature subset, 10개 seed, 5개 temperature를 config와 선택 manifest로 저장했습니다. 개별 예측·posterior 분산 cache, 통계 CSV, 실측 보고서를 생성하는 실행 코드를 준비했습니다. [variability_report.md](variability_report.md), [ours/README.md](ours/README.md).

## 5. 미해결 문제와 사람의 결정

- **환경**: pip 누락과 구버전 pip 문제를 환경 안에서만 보완해 설치 완료. Python 3.10.22 / torch 2.10.0+cu128. 공식 dependency pin 검사 및 pip check 통과. [env.txt](env.txt), [설치 이력](SETUP_STATUS.md).
- **검증 범위**: CPU 테스트 8개 통과. 공식 CLI와 합성 metric 비교 통과. 실제 모델 전체 baseline parity는 대기.
- **데이터 접근**: ScanNet은 약관/승인 필요. KITTI는 원 제공처 로그인 및 미러 조건 확인 필요. [접근 목록](dataset_access.md).
- **GPU 사용**: RTX PRO 6000 Blackwell Server Edition 2대 확인. 조회 시 모두 다른 작업으로 사용률 100%. 실행 장치와 시간을 정해야 함.
- **논문 비교**: 사람이 표·단위를 확정해 값 입력 필요. 결과에 맞추기 위한 설정 변경 없음.

공식 소스와 모델 가중치는 수정하지 않았습니다. 모든 미실행 항목은 결과를 추정해 채우지 않았습니다.
