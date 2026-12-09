#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/04_다중_해상도_앙상블_일부에서_이득/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

run sel_nyu ours.mskim.explore2 --dataset nyuv2 --split train --n 100 --conditions res768,res768_flip,res896,res896_flip,res1024
$PY -m ours.mskim.ensemble2 --dataset nyuv2 --split train "$RUN" --ref res768 --exprs "res768;mean(res768+res896);mean(res768+res896+res1024);mean(res768+res768_flip+res896+res896_flip);freq(res768,res1024,4);freq(res768,res896,4)"
run_diode sel_diode ours.mskim.explore2 --dataset diode --split dev --dev-n 100 --conditions res1024,res1024_flip,res896,res896_flip,res768,res1280
diode $PY -m ours.mskim.ensemble2 --dataset diode --split test --indices "$SPLITS/diode_dev100.txt" "$RUN" --ref res1024 --exprs "res1024;mean(res1024+res896);mean(res1024+res896+res768);mean(res1024+res1024_flip+res896+res896_flip);freq(res1024,res1280,4);freq(res1024,res896,4)"

# 평가용. 03번에서 이미 돌렸으면 RUN_test_nyu=<그 실행 폴더> 로 넘기면 다시 돌리지 않는다
run test_nyu ours.mskim.explore3 --dataset nyuv2 --split rest --conditions res768,res768_flip,res896,res896_flip,res1024
$PY -m ours.mskim.ensemble2 --dataset nyuv2 --split test "$RUN" --ref res768 --exprs "res768;mean(res768+res768_flip);mean(res768+res768_flip+res896+res896_flip)"
