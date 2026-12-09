#!/usr/bin/env bash
# Resolution sweep on NYUv2 train (100 images) with NF4 and bf16 DiT.
# Usage: PY=deeplearning bash ours/mskim/run_res_sweep.sh [GPU] [N]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PATH="$PATH:$ROOT/.conda/envs/marigold-v2/bin"
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1 DEPTH_ASSETS_DIR="$ROOT/assets"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MARIGOLD_RUN_OWNER=mskim
export CUDA_VISIBLE_DEVICES="${1:-0}"
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
N="${2:-100}"
PY="${PY:-python}"
mkdir -p logs/mskim
STAMP=$(date +%Y%m%d_%H%M%S)
"$PY" -u -m ours.mskim.screen --quant 4bit --split train --n "$N" \
  --conditions mean,res704,res768,res832,res896 2>&1 | tee "logs/mskim/ressweep_4bit_${STAMP}.log"
"$PY" -u -m ours.mskim.screen --quant none --split train --n "$N" \
  --conditions mean,res704,res768,res832 2>&1 | tee "logs/mskim/ressweep_none_${STAMP}.log"
