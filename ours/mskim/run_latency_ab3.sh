#!/bin/bash
# latency_ab3.py: exact speed-ups on top of the fast implementation (GPU = $1).
cd /home/shared/marigold-v2-baseline
export PATH="$HOME/.local/bin:$PATH:$PWD/.conda/envs/marigold-v2/bin" HF_HOME=$PWD/.cache/huggingface HF_HUB_OFFLINE=1 \
  DEPTH_ASSETS_DIR=$PWD/assets CUBLAS_WORKSPACE_CONFIG=:4096:8 MARIGOLD_RUN_OWNER=mskim CUDA_VISIBLE_DEVICES=$1 \
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
deeplearning -u -m ours.mskim.latency_ab3 --n 50 --repeats 3 > logs/mskim/latency_ab3.log 2>&1
