#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/10_가이던스_3종_효과x/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

run sel_cfg_nyu ours.mskim.explore4 --dataset nyuv2 --split train --n 100 --conditions res768,res768_cfg0,res768_cfg07,res768_cfg12,res768_cfg15,res768_cfg20,res768_cfg30,res768_mid50,res768_heun20,res768_heun50
$PY -m ours.mskim.cond_table "$RUN" --ref res768
run_diode sel_cfg_diode ours.mskim.explore4 --dataset diode --split dev --dev-n 100 --conditions res1024,res1024_cfg0,res1024_cfg07,res1024_cfg12,res1024_cfg15,res1024_cfg20
$PY -m ours.mskim.cond_table "$RUN" --ref res1024
run sel_slg_nyu ours.mskim.explore5 --dataset nyuv2 --split train --n 100 --conditions res768,res768_slg20-22-2,res768_slg20-22-5,res768_slg40-42-2,res768_slg8-10-2
$PY -m ours.mskim.cond_table "$RUN" --ref res768
run_diode sel_slg_diode ours.mskim.explore5 --dataset diode --split dev --dev-n 100 --conditions res1024,res1024_slg20-22-2,res1024_slg20-22-5,res1024_slg40-42-2,res1024_slg8-10-2
$PY -m ours.mskim.cond_table "$RUN" --ref res1024
run sel_ag_nyu ours.mskim.explore6 --dataset nyuv2 --split train --n 100 --conditions res768,res768_ag50-2,res768_ag50-5,res768_ag80-5,res768_ag0-1
$PY -m ours.mskim.cond_table "$RUN" --ref res768
run_diode sel_ag_diode ours.mskim.explore6 --dataset diode --split dev --dev-n 100 --conditions res1024,res1024_ag50-2,res1024_ag50-5,res1024_ag80-5,res1024_ag0-1
$PY -m ours.mskim.cond_table "$RUN" --ref res1024
