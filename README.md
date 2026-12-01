# Marigold V2 베이스라인과 VAE 변동성 실험

팀원이 같은 모델·데이터·평가 규칙으로 실험을 시작할 수 있는 프로젝트입니다.
작업 위치는 `/home/shared/marigold-v2-baseline`입니다. 공식 소스는 `upstream/marigold-v2/`에 원본 그대로 보관하고, 추가 코드는 `ours/`에만 작성했습니다.

**현재는 실험 준비 단계입니다. 실제 모델 가중치·평가 데이터는 받지 않았고, 베이스라인·랜덤성·변동성 GPU 측정은 미실행입니다.** CSV의 빈칸은 0점이 아니라 미측정을 뜻합니다. 실제 검증 범위와 환경 설치 결과는 [SETUP_STATUS.md](SETUP_STATUS.md)를 확인하세요.

## 먼저 읽을 문서

| 목적 | 문서 |
|---|---|
| 현재 완료/미완료 및 설치 이력 | [SETUP_STATUS.md](SETUP_STATUS.md) |
| 코드 근거가 있는 평가 규칙 | [protocol.md](protocol.md) |
| 데이터 다운로드 가능 여부 | [dataset_access.md](dataset_access.md) |
| 실행 명령·API·측정 정의 | [ours/README.md](ours/README.md) |
| 요청한 5개 항목의 최종 보고 | [final_report.md](final_report.md) |
| 변경하면 안 되는 규칙 | [AGENTS.md](AGENTS.md) |

## 프로젝트 구조

```text
marigold-v2-baseline/
├── upstream/marigold-v2/       # 공식 저장소, 고정 커밋, 수정 금지
├── ours/                      # API, 실행·평가·다운로드·기록 도구
├── configs/experiment.json    # seed, 이미지 수, temperature, 평가 설정
├── manifests/                 # 이미지 인덱스, split 해시, 환경·모델 출처
├── assets/                    # 추후 다운로드할 공식 모델·허용 데이터
├── results/
│   ├── paper_reference.csv    # 사람이 논문 값을 입력하는 유일한 표
│   ├── baseline.csv           # 실측/논문/차이, 미실행 상태 포함
│   ├── variability.csv        # 이미지·temperature별 실측 결과
│   └── runs/                  # 실행별 설정·출처·원본 결과, 별도 보존
├── cache/                     # raw 예측, 정렬된 depth, posterior 통계
├── tests/                     # CPU 검증. 연구 결과와 구분
├── logs/                      # 설치 및 검증 원본 로그
└── .conda/envs/marigold-v2/    # 다른 프로젝트와 분리된 Python 환경
```

## 시작하기

다른 서버에서 프로젝트를 받을 때는 공식 저장소 submodule도 함께 받습니다.

```bash
git clone --recurse-submodules https://github.com/huiwonjeong0116/momonga.git
cd momonga
bash ours/setup.sh
```

일반 `git clone`으로 받은 경우 `git submodule update --init --recursive`를 실행하면 됩니다. 공식 저장소는 위에서 고정한 커밋을 사용합니다. 최초 설치에서 pip 오류가 나면 [설치 이력과 재개 방법](SETUP_STATUS.md)을 확인하세요.

현재 서버에 이미 구성된 환경은 다음과 같이 사용합니다.

```bash
cd /home/shared/marigold-v2-baseline
source ours/activate.sh
python -m ours.cli --help
python -m ours.cli doctor
python -m unittest discover -s tests -v
```

새 서버의 작업 폴더 이름은 달라도 됩니다. 셋업·활성화 스크립트는 프로젝트의 현재 위치를 기준으로 환경 경로를 계산합니다. 설치 실패 시 자동으로 모델 설정을 바꾸지 않습니다. pip 누락에 대한 재개 명령은 `bash ours/setup.sh --resume-env`이며, 이유는 상태 문서에 기록했습니다.

## 실험을 진행할 순서

1. `env.txt`와 [데이터 접근 목록](dataset_access.md)을 확인하고 사용할 GPU 시간을 확보합니다.
2. 공개 모델·허용 데이터만 내려받고 `audit-data`, `index-assets`를 실행합니다.
3. 공식 기본 설정의 `baseline`을 실행합니다. 데이터셋 전체 이미지 수가 맞아야 완료로 기록됩니다.
4. `verify-parity`로 공식 RNG 흐름에서 추가 인코더의 sample/T=1 결과가 원본 예측과 비트 단위로 같은지 확인합니다.
5. `randomness`, `variability`를 실행합니다. 명령과 산출물은 [실행 안내](ours/README.md)에 있습니다.
6. 사람이 논문 표를 `results/paper_reference.csv`에 입력한 뒤 `compare-paper`를 실행합니다.

공식 기본값은 Log-stage2, ensemble 1, DiT 1회, bf16/NF4, PPD log RANSAC입니다. 추론용 `scripts/infer.py`와 벤치마크용 런처의 전처리를 혼용하지 않습니다. 특히 ETH3D 입력은 1008×672입니다.

## 재현성을 유지하는 원칙

- 모델 학습·가중치 저장·adapter merge를 하지 않습니다. 공개 checkpoint를 읽고 모든 파라미터를 freeze합니다.
- `upstream_commit`은 `9926d93b0780de5f64bee20895b25a56a98ffbf8`로 고정했습니다. 런처가 커밋과 tracked 파일 변경 여부를 검사합니다.
- 각 실행은 명령, seed, 설정, 코드·split·모델 해시, 패키지 버전을 보존합니다. CUDA 환경과 데이터 입력 해시도 기록합니다.
- 예측 파일이 없거나 지표가 NaN이면 해당 실행을 실패로 처리합니다. 일부 이미지 결과를 전체 베이스라인으로 승격하지 않습니다.
- 정렬·정밀도·해상도·ensemble을 논문 값에 맞추기 위해 조절하지 않습니다.
- `cache/`와 원본 `results/runs/`는 재실행 때 덮어쓰지 않습니다. 최상위 CSV/보고서는 최근 성공 실행의 요약입니다.

공식 출처: [Marigold V2 저장소](https://github.com/huawei-bayerlab/marigold-v2). 논문 수치는 자동으로 채우지 않았습니다.
