#!/bin/bash
# Wait for the DIODE held-out run to finish, then flip-TTA latency A/B: NF4, then predeqc (GPU = $1).
cd /home/shared/marigold-v2-baseline
until /usr/bin/python3 -c "
import sys;s=open('logs/mskim/explore3_diode_rest671.log').read()
sys.exit(0 if ('[671/671]' in s or 'Traceback' in s) else 1)"; do sleep 30; done
sleep 60
export PATH="$HOME/.local/bin:$PATH:$PWD/.conda/envs/marigold-v2/bin" HF_HOME=$PWD/.cache/huggingface HF_HUB_OFFLINE=1 \
  DEPTH_ASSETS_DIR=$PWD/assets CUBLAS_WORKSPACE_CONFIG=:4096:8 MARIGOLD_RUN_OWNER=mskim CUDA_VISIBLE_DEVICES=$1 \
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
deeplearning -u -m ours.mskim.latency_flip --n 50 --repeats 3 --weights nf4 > logs/mskim/latency_flip_nf4.log 2>&1
deeplearning -u -m ours.mskim.latency_flip --n 50 --repeats 3 --weights predeqc > logs/mskim/latency_flip_predeqc.log 2>&1
