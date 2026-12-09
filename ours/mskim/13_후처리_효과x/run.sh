#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/13_후처리_효과x/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

run sel_nyu ours.mskim.explore2 --dataset nyuv2 --split train --n 100 --conditions res768,res640
$PY -m ours.mskim.posthoc --dataset nyuv2 --split train --run "$RUN" --cond res768 --lo res640
run_diode sel_diode ours.mskim.explore2 --dataset diode --split dev --dev-n 100 --conditions res1024,res896
$PY -m ours.mskim.posthoc --dataset diode --split test --run "$RUN" --cond res1024 --lo res896 --indices "$SPLITS/diode_dev100.txt"
