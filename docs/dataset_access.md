# 데이터 접근 및 준비 상태

확인일: 2026-12-01 (Asia/Seoul). 실제 평가 데이터 다운로드는 **미실행**입니다.
공식 README에 연결된 [평가 미러](https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/)만 사용합니다. 학습·normal·completion·see-through 데이터는 이 작업에 포함하지 않습니다.

| 데이터셋 | split 이미지 수 | 접근 조사 | 현재 조치 |
|---|---:|---|---|
| DIODE | 771 | [공식 README 연결 디렉터리](https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/diode/) 공개, `diode_val.tar` 약 6.0G 표시 | 다운로드 계획 제공, 미실행 |
| ETH3D | 454 | [연결 디렉터리](https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/eth3d/) 공개, `eth3d.tar` 약 46G 표시 | 다운로드 계획 제공, 미실행 |
| NYUv2 | 654 | [연결 디렉터리](https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/nyuv2/) 공개, `nyu_labeled_extracted.tar` 약 1.0G 표시 | 다운로드 계획 제공, 미실행 |
| KITTI | 697 | [원 제공처 depth 다운로드](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction)가 로그인으로 연결됨. Marigold 미러의 이용 허용 범위는 미확인 | 다운로드 차단, 사람이 접근 조건 확인 |
| ScanNet | 800 | [원 제공처 안내](https://github.com/ScanNet/ScanNet/blob/master/README.md#scannet-data)에 Terms of Use 서명·기관 이메일 요청 명시 | 다운로드 차단, 직접 동의/요청하지 않음 |

공개 디렉터리 접근 가능성은 데이터 라이선스가 없다는 뜻이 아닙니다. 현재 확인한 다운로드 경로에서 별도의 가입·동의 절차가 드러난 항목을 차단했습니다. 401/403, 로그인 화면, 추가 약관·승인 요구가 나타나면 중단하고 기록합니다. 사람이 이미 적법하게 준비한 데이터는 아래 경로에 배치한 후 검증할 수 있습니다.

```text
assets/datasets/marigold_depth_eval/
├── diode/
├── eth3d/
├── kitti/
├── nyuv2/
└── scannet/
```

`python main.py infer download-data nyuv2`는 계획만 표시합니다. `--execute`가 있어야 실제 내려받고 압축을 해제합니다. KITTI·ScanNet은 이 옵션으로도 다운로드하지 않습니다. 공식 README의 전체 재귀 다운로드 명령은 접근 보류 데이터까지 포함하므로 그대로 자동 실행하지 않습니다.

다운로드 후 `python main.py infer audit-data`로 split의 RGB·GT·추가 depth/mask 파일을 모두 확인합니다. `manifests/data_audit.json`에 누락 파일과 실제 준비된 수를 기록합니다. split 파일의 마지막 줄에 개행이 없는 경우가 있으므로 `wc -l` 대신 비어 있지 않은 레코드 수를 셌습니다. 이미지 수는 디렉터리 전체 파일 수가 아니라 **공식 평가 split의 RGB 개수**입니다.

`manifests/model_sources.json`은 가중치를 받지 않고 공식 Hugging Face 두 저장소의 revision과 공개 여부만 조회한 기록입니다. DINOv3와 LayeredDepth-Syn은 공식 다운로더에서도 gated 옵션으로 분리되어 있고, 이번 depth 베이스라인에는 필요하지 않으므로 받지 않습니다 (`third_party/marigold-v2/scripts/download_assets.py:82–96`).
