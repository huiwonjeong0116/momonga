#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/16_1단계_체크포인트_섞기_일부에서_이득/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# 1단계 체크포인트 (공개, 로그인 불필요)
CK="$ROOT/cache/mskim/checkpoints/depth/Log-stage1/trainables.safetensors"
[ -f "$CK" ] || HF_HUB_OFFLINE=0 "$PY" -c "from huggingface_hub import hf_hub_download as d; d('huawei-bayerlab/marigold-v2-0', 'depth/Log-stage1/trainables.safetensors', local_dir='$ROOT/cache/mskim/checkpoints', token=False)"
# 선택용
run sel_nyu ours.mskim.explore8 --dataset nyuv2 --split train --n 100 --conditions res768,res768_wi100,res768_flip,res768_wi0,res768_wf0,res768_wi50,res768_wi150
$PY -m ours.mskim.stage_table "$RUN" --dataset nyuv2 --split train --b res768
run_diode sel_diode ours.mskim.explore8 --dataset diode --split dev --dev-n 100 --conditions res1024,res1024_flip,res1024_wi0,res1024_wf0,res1024_wi50,res1024_wi150
diode $PY -m ours.mskim.stage_table "$RUN" --dataset diode --split test --b res1024 --indices "$SPLITS/diode_dev100.txt"
# 평가용: 2단계(res, flip)와 1단계(wi0, wf0)를 한 실행에서 (원래는 2단계 예측을 08번의 평가용 실행에서 가져옴)
run test_nyu ours.mskim.explore8 --dataset nyuv2 --split test --n 654 --conditions res768,res768_flip,res768_wi0,res768_wf0
NYU_RUN=$RUN
run_diode test_diode ours.mskim.explore8 --dataset diode --split rest --dev-n 100 --conditions res1024,res1024_flip,res1024_wi0,res1024_wf0
$PY -m ours.mskim.best_table3 --nyu-runs "$NYU_RUN" "$NYU_RUN" --diode-runs "$RUN" "$RUN"
