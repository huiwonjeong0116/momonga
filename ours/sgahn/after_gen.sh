#!/usr/bin/env bash
# Wait for the NYU train 795 generation, then build its table and run the train-on-795 analyses.
set -u
cd /home/sgahn/momonga
PID=$(cat logs/sgahn/gen_nyu_train795.pid)
while kill -0 "$PID" 2>/dev/null; do sleep 30; done
PY=/home/shared/marigold-v2-baseline/.conda/envs/marigold-v2/bin/python
export HF_HUB_OFFLINE=1 DEPTH_ASSETS_DIR=/home/shared/marigold-v2-baseline/assets CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
$PY ours/sgahn/collect.py --ladder nyu_train795 --out results/sgahn/table_nyu_train795.csv --workers 16 || exit 1
export OMP_NUM_THREADS=8
{
  for n in 100 200 400 795; do
    $PY -W ignore ours/sgahn/analyze.py results/sgahn/table_nyu_test.csv --train results/sgahn/table_nyu_train795.csv --train-n $n
  done
  $PY -W ignore ours/sgahn/analyze.py results/sgahn/table_diode_rest.csv --train results/sgahn/table_nyu_train795.csv
  $PY -W ignore ours/sgahn/analyze.py results/sgahn/table_nyu_train795.csv
} > results/sgahn/analysis_v2_train795.txt 2>&1
echo done > logs/sgahn/after_gen.done
