#!/usr/bin/env bash
# Screening on NYUv2 train (100 images): NF4 all conditions, then 8bit and bf16 DiT.
# Usage: bash ours/mskim/run_screen.sh [GPU] [N]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PATH="$ROOT/.conda/envs/marigold-v2/bin:$PATH"
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1 DEPTH_ASSETS_DIR="$ROOT/assets"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MARIGOLD_RUN_OWNER=mskim
export CUDA_VISIBLE_DEVICES="${1:-0}"
# Shared repo is owned by another user; allow git reads for this process only.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
N="${2:-100}"
# Process name shown in ps/nvidia-smi: pass PY=<bare name on PATH>, default python.
PY="${PY:-python}"
mkdir -p logs/mskim
STAMP=$(date +%Y%m%d_%H%M%S)
"$PY" -u -m ours.mskim.screen --quant 4bit --split train --n "$N" --conditions full --check-api \
  2>&1 | tee "logs/mskim/screen_4bit_${STAMP}.log"
for q in 8bit none; do
  "$PY" -u -m ours.mskim.screen --quant "$q" --split train --n "$N" --conditions short \
    2>&1 | tee "logs/mskim/screen_${q}_${STAMP}.log"
done
