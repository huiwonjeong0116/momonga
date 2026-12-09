# Common settings for the experiment folders. Source from a run.sh:  source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
# GPU=<id> selects the GPU (default 0). PY=<python executable> (default: python of .conda/envs/marigold-v2).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PATH="$ROOT/.conda/envs/marigold-v2/bin:$PATH"
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1 DEPTH_ASSETS_DIR="$ROOT/assets"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MARIGOLD_RUN_OWNER=mskim CUDA_VISIBLE_DEVICES="${GPU:-0}"
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
PY="${PY:-python}"
DIODE_ROOT="$ROOT/cache/mskim/data"      # DIODE val under $DIODE_ROOT/diode/{indoors,outdoor}
SPLITS="$ROOT/cache/mskim/splits"        # DIODE selection / evaluation index lists
mkdir -p logs/mskim "$SPLITS"
cp -n "$ROOT"/ours/mskim/splits/*.txt "$SPLITS"/

# run NAME MODULE ARGS...: run a module, log to logs/mskim/repro_NAME.log, set RUN to its run folder.
# If RUN_NAME is already set to a run folder, that run is reused and nothing is executed.
run() {
  local name=$1 var="RUN_$1"; shift
  if [ -n "${!var:-}" ]; then RUN=${!var}; echo "reuse $name: $RUN"; return; fi
  "$PY" -u -m "$@" 2>&1 | tee "logs/mskim/repro_$name.log"
  RUN=$(sed -n 's/^RUN_DIR=//p' "logs/mskim/repro_$name.log" | head -n 1)
}
diode() { MARIGOLD_DEPTH_EVAL_DATASET_ROOT="$DIODE_ROOT" "$@"; }
run_diode() { export MARIGOLD_DEPTH_EVAL_DATASET_ROOT="$DIODE_ROOT"; run "$@"; unset MARIGOLD_DEPTH_EVAL_DATASET_ROOT; }
