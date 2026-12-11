#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/14_위치_인코딩_늘리기_채택_후보/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# CPU 검사: 배율 1이면 원래 위치 인코딩과 비트 단위로 같은지
$PY -m ours.mskim.explore7 --check
# 선택용
run sel_nyu ours.mskim.explore7 --dataset nyuv2 --split train --n 100 --conditions res768,res640,res640_rp120,res640_rp110,res640_rl120,res640_to24,res768_rp100,res896,res896_rp86
$PY -m ours.mskim.cond_table "$RUN" --ref res640
run sel_nyu2 ours.mskim.explore7 --dataset nyuv2 --split train --n 100 --conditions res640,res640_rp130,res640_rp140,res640_rp150
$PY -m ours.mskim.cond_table "$RUN" --ref res640
run_diode sel_diode ours.mskim.explore7 --dataset diode --split dev --dev-n 100 --conditions res1024,res1024_rp75,res1024_rp87,res1024_rl75,res1024_to24
$PY -m ours.mskim.cond_table "$RUN" --ref res1024
# 평가용: NYU 654장 (Baseline 대비 숫자는 99_최종_표의 Baseline 실행과 같은 이미지로 비교)
run test_nyu ours.mskim.explore7 --dataset nyuv2 --split test --n 654 --conditions res640,res640_rp120,res640_rp130
$PY -m ours.mskim.cond_table "$RUN" --ref res640
