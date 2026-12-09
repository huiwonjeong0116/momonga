#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/05_실외_실패_분석_게이트_효과x/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# 03번의 평가용 DIODE 실행이 필요하다: RUN_test_diode=<실행 폴더>
run_diode test_diode ours.mskim.explore3 --dataset diode --split rest --dev-n 100 --conditions res1024,res1024_flip,res896,res896_flip
diode $PY -m ours.mskim.outdoor_analysis "$RUN" --indices "$SPLITS/diode_rest671.txt" --a res1024 --b res1024_flip
# flip_gate.py는 aga01의 실행 폴더 이름이 코드에 적혀 있다 (README의 주의 참고)
$PY -m ours.mskim.flip_gate
