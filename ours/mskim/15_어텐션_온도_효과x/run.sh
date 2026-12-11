#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/15_어텐션_온도_효과x/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

run sel_nyu ours.mskim.explore7 --dataset nyuv2 --split train --n 100 --conditions res640,res640_at975,res640_at950,res640_ai975
$PY -m ours.mskim.cond_table "$RUN" --ref res640
run_diode sel_diode ours.mskim.explore7 --dataset diode --split dev --dev-n 100 --conditions res1024,res1024_at1038,res1024_at1075,res1024_ai1038
$PY -m ours.mskim.cond_table "$RUN" --ref res1024
