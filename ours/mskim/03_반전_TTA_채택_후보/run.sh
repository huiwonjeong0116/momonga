#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/03_반전_TTA_채택_후보/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# 선택용
run sel_nyu ours.mskim.explore4 --dataset nyuv2 --split train --n 100 --conditions res768,res768_flip,res768_lflip
$PY -m ours.mskim.ensemble2 --dataset nyuv2 --split train "$RUN" --ref res768 --exprs "res768;mean(res768+res768_flip);res768_lflip"
run_diode sel_diode ours.mskim.explore4 --dataset diode --split dev --dev-n 100 --conditions res1024,res1024_flip,res1024_lflip
diode $PY -m ours.mskim.ensemble2 --dataset diode --split test --indices "$SPLITS/diode_dev100.txt" "$RUN" --ref res1024 --exprs "res1024;mean(res1024+res1024_flip);res1024_lflip"

# 평가용 (04번 폴더도 같은 실행을 쓴다)
run test_nyu ours.mskim.explore3 --dataset nyuv2 --split rest --conditions res768,res768_flip,res896,res896_flip,res1024
$PY -m ours.mskim.ensemble2 --dataset nyuv2 --split test "$RUN" --ref res768 --exprs "res768;mean(res768+res768_flip)"
run_diode test_diode ours.mskim.explore3 --dataset diode --split rest --dev-n 100 --conditions res1024,res1024_flip,res896,res896_flip
diode $PY -m ours.mskim.ensemble2 --dataset diode --split test --indices "$SPLITS/diode_rest671.txt" "$RUN" --ref res1024 --exprs "res1024;mean(res1024+res1024_flip)"

# 시간, 묶음 추론
run lat_nf4 ours.mskim.latency_flip --n 50 --repeats 3 --weights nf4
run lat_predeqc ours.mskim.latency_flip --n 50 --repeats 3 --weights predeqc
run batch ours.mskim.batch_check --n 30
