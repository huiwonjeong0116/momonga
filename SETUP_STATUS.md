# 셋업 상태와 검증 기록

작성일: 2026-12-01, Asia/Seoul. 대상: `/home/shared/marigold-v2-baseline`.

## 현재 상태

| 단계 | 상태 | 근거/남은 일 |
|---|---|---|
| 공식 저장소 clone·커밋 고정 | 완료 | `9926d93b0780de5f64bee20895b25a56a98ffbf8`, tracked source 변경 없음 |
| 격리 환경 설치 | 완료, 환경 보완 이력 있음 | Python 3.10.22, torch 2.10.0+cu128, torchvision 0.25.0+cu128; 공식 pyproject pin 일치, pip check 통과 |
| 환경·GPU 기록 | 완료 | `env.txt`, `manifests/environment.json`, `logs/gpu_host.csv` |
| 코드 근거 평가 프로토콜 | 완료 | `protocol.md`, 파일 경로·줄 번호 포함 |
| 공식 split 수·고유 경로 검증 | 완료 | DIODE 771 / ETH3D 454 / KITTI 697 / NYUv2 654 / ScanNet 800 |
| 데이터·가중치 준비 | NYUv2 및 모델 완료 | 고정 revision 모델의 크기·LFS SHA-256 검증, NYUv2 654장 확인. `logs/hwjeong/`에 전송 로그 보존 |
| 실제 데이터 개수 검증 | NYUv2 완료 | 654/654장, 필수 1,962개 파일 검증. 다른 데이터셋 미준비. `manifests/data_audit.json` |
| 공식 baseline | NYUv2 완료 | 654장, AbsRel 0.03589011 / δ1 0.98002935. `baseline_20261201T135926.614811Z` |
| encode/predict/evaluate 및 실행 도구 | 단일 이미지 실제 모델 검증 통과 | `ours/hwjeong/first_run.md`, 공식 graph와 비트 단위 일치 |
| CPU 검증 | 통과 | 아래 8개 테스트 및 공식 CLI와 합성 데이터 결과 비교 |
| 실제 GPU baseline parity | 실행 중 | `parity_20261201T140850.541690Z`. 이 단계 통과 전 variability 실행 차단 |
| 실제 모델 랜덤성 검사 | NYUv2 1장 통과 | 같은 seed 동일, 다른 sample seed 다름, 다른 mean seed 동일. `randomness_check.md` |
| 실제 변동성 측정·temperature sweep | 미실행 | `variability_report.md`, 값 없는 CSV |
| 논문 값 및 수치 차이 조사 | 미실행 | 사람 입력 전용 `results/paper_reference.csv`는 비워둠 |

## 공식 환경 설치의 실패와 복구

1. 공식 `setup/setup_env.sh marigold-v2 cu128` 실행: conda Python 환경은 생성됐으나 `No module named pip`로 중단. `logs/setup_env.log` 보존.
2. 중단 사실을 보고한 뒤 사용자의 계속 진행 요청에 따라 프로젝트 전용 환경에서 `python -m ensurepip --upgrade` 수행. bootstrap pip 23.0.1이 wheel 이름 메타데이터를 처리하지 못해 sdist 경로로 이동했고, PyTorch index에 `flit_core`가 없어 재차 실패. `logs/setup_resume.log` 보존.
3. 해당 환경의 **설치 도구만** `pip==26.0.1`로 갱신하고 공식 torch/torchvision 및 `pip install -e upstream/marigold-v2` 명령을 재실행. 완료 후 `pip check` 통과. `logs/setup_pip_upgrade.log` 보존.
4. 우리 package는 같은 환경에 `pip install --no-deps -e .`로 설치. 모든 공식 고정 의존성 버전이 일치함을 검사.

공식 setup 파일·requirements·모델 설정을 수정하지 않았습니다. 환경 보완 조치는 `ours/setup.sh --resume-env`로 재실행할 수 있습니다. 완전 무수정 설치가 최초 시도부터 성공한 것으로 보고하지 않습니다.

환경 snapshot: `requirements.lock.txt`와 `conda-linux-64.lock.txt`. pip freeze의 editable 경로는 이 서버의 절대 경로이므로 다른 서버에서는 `ours/setup.sh`로 상대 위치를 유지해 설치합니다.

## 실제 확인한 GPU

- 호스트 GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition ×2.
- 메모리: 각각 97,887 MiB (`nvidia-smi` 표시).
- 드라이버: 595.58.03. 드라이버의 CUDA 호환 표시 13.2와 PyTorch CUDA build 12.8은 서로 다른 항목입니다.
- 호스트에서 설치 환경의 `torch.cuda.is_available()`는 True.
- 격리된 기본 세션에서는 GPU/드라이버에 접근하지 못했습니다. 이는 GPU가 없는 서버라는 뜻이 아닙니다.
- 조회 시 두 GPU 사용률이 모두 100%였으며, 기존 작업에 추론 부하를 추가하지 않았습니다.

## 실행한 검증

명령:

```bash
CUDA_VISIBLE_DEVICES='' .conda/envs/marigold-v2/bin/python -m unittest discover -s tests -v
```

8개 테스트 통과 (`logs/cpu_tests.log`):

1. 공식 split 행 수·중복 검사, 50장 선택의 결정성.
2. sample/T=1의 posterior.sample 동등성과 RNG 원상 복원.
3. mean/T=0의 seed 독립성, temperature 배율, 잘못된 T 거부.
4. 유효 mask만 사용한 pixel std·p95·상위 5% 통계.
5. 부분 baseline CSV를 전체 재현으로 수집하지 않는지 검사.
6. **공식 encoder 노드 + 실제 diffusers 분포 + 합성 VAE**에서 bf16 sample/T=1의 비트 단위 일치와 posterior 기록 검사.
7. ETH3D 평가 해상도 2048×1360 및 empty mask 실패 처리.
8. 합성 NYUv2·DIODE 파일을 공식 평가 CLI와 공통 evaluator로 각각 채점해 AbsRel/δ1/δ2/δ3를 소수점 7자리까지 비교.

공식 inference/evaluation CLI의 `--help`, API·공식 모델 모듈 import, Python compile 및 shell 구문 검사를 실행했습니다. 이 테스트용 수치는 연구 결과 CSV에 넣지 않았습니다.

CPU import 중 bitsandbytes가 optional CPU 4-bit kernel package `kernels` 부재 메시지를 출력했지만 import와 위 테스트는 통과했습니다. 이 프로젝트의 실제 모델 추론은 공식 CUDA 경로를 사용합니다. CPU 4-bit 추론은 검증/지원 대상으로 삼지 않았으며, 이를 해결하려고 공식 의존성을 임의로 추가하지 않았습니다.

## 사람이 이어서 결정할 사항

- 데이터 접근: ScanNet 약관/승인 및 KITTI 미러 이용 조건 확인. 도구가 대신 동의하거나 로그인하지 않습니다.
- GPU: GPU 0 사용은 승인됨. 개인 실행 경로와 단계별 명령은 `ours/hwjeong/README.md` 참고.
- 논문: 비교할 표와 단위를 확인해 `paper_reference.csv`에 직접 입력.
- 실측 후: 변동성이 연구를 진행할 만큼 큰지, 어떤 정확도/비용 차이를 실질적 개선으로 볼지 결정.

GPU 0의 단일 이미지 파이프라인은 완료했습니다. 전체 baseline parity, 데이터셋 수준 성능 개선, 모든 이미지의 결정성은 아직 검증되지 않았습니다. 현재 실행 상태는 `logs/hwjeong/job_status.txt`, 첫 실측 기록은 `ours/hwjeong/first_run.md`를 확인합니다.
