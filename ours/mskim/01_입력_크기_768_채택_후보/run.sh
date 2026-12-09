#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/01_입력_크기_768_채택_후보/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# 선택용: NYU 100장 (채널, 정밀도, 입력 크기)
run sel_screen ours.mskim.screen --quant 4bit --split train --n 100 --conditions full --check-api
run sel_res    ours.mskim.screen --quant 4bit --split train --n 100 --conditions mean,res704,res768,res832,res896
$PY -m ours.mskim.analyze "$RUN" --ref mean
for q in 8bit none; do run sel_$q ours.mskim.screen --quant $q --split train --n 100 --conditions short; done
run sel_nyu ours.mskim.explore2 --dataset nyuv2 --split train --n 100 --conditions res768,res640,res704,res832,res896,res1024
$PY -m ours.mskim.cond_table "$RUN" --ref res768
run_diode sel_diode ours.mskim.explore2 --dataset diode --split dev --dev-n 100 --conditions res1024,res768,res896,res1152,res1280,res1536
$PY -m ours.mskim.cond_table "$RUN" --ref res1024

# 평가용: NYU 654장, DIODE 771장 (Baseline = official_s2025)
run test_nyu ours.mskim.screen --quant 4bit --split test --n 654 --conditions official_s2025,mean,res768
$PY -m ours.mskim.analyze "$RUN" --ref official_s2025
run_diode test_diode ours.mskim.screen --dataset diode --quant 4bit --split test --n 771 --conditions official_s2025,mean,res640,res768,res896
