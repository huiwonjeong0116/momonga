#!/usr/bin/env bash
# Continue the already running model download, then verify and run GPU stages.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"
MODEL_DOWNLOAD_PID="${1:?Pass the PID of the active model downloader}"
[[ "$MODEL_DOWNLOAD_PID" =~ ^[0-9]+$ ]]
mkdir -p logs/hwjeong
exec 9>logs/hwjeong/pipeline.lock
flock -n 9 || { echo 'Another hwjeong pipeline is already active'; exit 1; }
export CUDA_VISIBLE_DEVICES=0
export MARIGOLD_RUN_OWNER=hwjeong
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
export HF_HUB_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
STATUS=logs/hwjeong/job_status.txt
trap 'code=$?; if (( code != 0 )); then echo "failed exit=$code $(date -Is)" > "$STATUS"; fi' EXIT
echo "waiting_for_models pid=$MODEL_DOWNLOAD_PID $(date -Is)" > "$STATUS"
while [[ -r "/proc/$MODEL_DOWNLOAD_PID/cmdline" ]] &&
  tr '\0' ' ' < "/proc/$MODEL_DOWNLOAD_PID/cmdline" | grep -q 'ours.cli download-models'; do
  sleep 15
done
echo "preparing $(date -Is)" > "$STATUS"
.conda/envs/marigold-v2/bin/python -u -m ours.hwjeong.prepare
echo "running_pipeline $(date -Is)" > "$STATUS"
bash ours/hwjeong/pipeline.sh
echo "complete $(date -Is)" > "$STATUS"
