#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/07_어려운_이미지_추가추론_효과x/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

run sel_nyu ours.mskim.explore2 --dataset nyuv2 --split train --n 100 --conditions res768,res768_flip,res896,res896_flip
$PY -m ours.mskim.adaptive "$RUN" --dataset nyuv2 --split train --base res768,res768_flip --extra res896,res896_flip --ref res768
