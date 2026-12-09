#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/11_타일_고해상도_효과x/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

run sel_nyu ours.mskim.explore2 --dataset nyuv2 --split train --n 100 --conditions res768,tile960_2x2,tile1152_2x2,tile1152_3x3,tile1536_3x3
$PY -m ours.mskim.cond_table "$RUN" --ref res768
run_diode sel_diode ours.mskim.explore2 --dataset diode --split dev --dev-n 100 --conditions res1024,tile1024_2x2,tile1280_3x3,tile1536_3x3
$PY -m ours.mskim.cond_table "$RUN" --ref res1024
