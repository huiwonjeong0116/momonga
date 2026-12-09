#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/09_추론_설정_변경_효과x/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

run sel_t_nyu ours.mskim.explore2 --dataset nyuv2 --split train --n 100 --conditions res768,res768_t300,res768_t400,res768_t450,res768_t550,res768_t600,res768_t700,res768_ctx1,res768_ctx2,res768_ctx3,res768_ctx4,res768_ctx5,res768_ctx6,res768_ctx7,res768_txt
$PY -m ours.mskim.cond_table "$RUN" --ref res768
run sel_step_nyu ours.mskim.explore5 --dataset nyuv2 --split train --n 100 --conditions res768,res768_aa,res768_vs90,res768_vs95,res768_vs105,res768_vs110,res768_lora90,res768_lora95,res768_lora105,res768_lora110,res768_rsbic,res768_rsbil
$PY -m ours.mskim.cond_table "$RUN" --ref res768
run_diode sel_step_diode ours.mskim.explore5 --dataset diode --split dev --dev-n 100 --conditions res1024,res1024_vs90,res1024_vs95,res1024_vs105,res1024_vs110,res1024_lora90,res1024_lora95,res1024_lora105,res1024_lora110
$PY -m ours.mskim.cond_table "$RUN" --ref res1024
run_diode sel_t_diode ours.mskim.explore6 --dataset diode --split dev --dev-n 100 --conditions res1024,res1024_t450,res1024_t475,res1024_t525,res1024_t550
$PY -m ours.mskim.cond_table "$RUN" --ref res1024
