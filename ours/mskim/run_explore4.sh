#!/bin/bash
# explore4.py runs. $1 = GPU, $2 = nyu | diode, $3 = split (train/dev/rest/test), $4 = n, $5 = conditions, $6 = log name
cd /home/shared/marigold-v2-baseline
export PATH="$HOME/.local/bin:$PATH:$PWD/.conda/envs/marigold-v2/bin" HF_HOME=$PWD/.cache/huggingface HF_HUB_OFFLINE=1 \
  DEPTH_ASSETS_DIR=$PWD/assets CUBLAS_WORKSPACE_CONFIG=:4096:8 MARIGOLD_RUN_OWNER=mskim CUDA_VISIBLE_DEVICES=$1 \
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
if [ "$2" = diode ]; then
  export MARIGOLD_DEPTH_EVAL_DATASET_ROOT=$PWD/cache/mskim/data
  deeplearning -u -m ours.mskim.explore4 --dataset diode --split $3 --dev-n 100 --n $4 --conditions $5 > logs/mskim/$6.log 2>&1
else
  deeplearning -u -m ours.mskim.explore4 --dataset nyuv2 --split $3 --n $4 --conditions $5 > logs/mskim/$6.log 2>&1
fi
