#!/usr/bin/env bash
# Run prepared NYUv2 inputs through GPU smoke, baseline, parity, variability.
# Preparation commands are in README.md. Stop immediately on any failure.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"
source ours/activate.sh
export CUDA_VISIBLE_DEVICES=0
export MARIGOLD_RUN_OWNER=hwjeong
mkdir -p logs/hwjeong
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
for stage in smoke baseline; do
  python -u -m ours.hwjeong.run "$stage" 2>&1 | tee "logs/hwjeong/${STAMP}_${stage}.log"
done
BASELINE_RUN=$(tail -n 1 "logs/hwjeong/${STAMP}_baseline.log")
test -f "$BASELINE_RUN/status.json"
python -u -m ours.hwjeong.run parity --baseline-run "$BASELINE_RUN" 2>&1 | tee "logs/hwjeong/${STAMP}_parity.log"
python -u -m ours.hwjeong.run variability 2>&1 | tee "logs/hwjeong/${STAMP}_variability.log"
