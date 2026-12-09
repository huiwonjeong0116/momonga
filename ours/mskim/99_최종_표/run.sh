#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/99_최종_표/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# 01, 03, 08번의 평가용 실행이 있어야 한다. 실행 폴더 이름이 코드에 적혀 있다 (README의 주의 참고)
$PY -m ours.mskim.best_table
$PY -m ours.mskim.best_table2 --nyu-run "${RUN_test_nyu:?08번의 NYU 평가용 실행 폴더}" --diode-run "${RUN_test_diode:?08번의 DIODE 평가용 실행 폴더}"
