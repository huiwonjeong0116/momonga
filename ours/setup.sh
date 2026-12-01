#!/usr/bin/env bash
# New machine: official setup. Existing Python-only env: --resume-env.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CONDA_ENVS_PATH="${PROJECT_ROOT}/.conda/envs"
export CONDA_PKGS_DIRS="${PROJECT_ROOT}/.conda/pkgs"
export PIP_CACHE_DIR="${PROJECT_ROOT}/.cache/pip"
PROJECT_PY="${CONDA_ENVS_PATH}/marigold-v2/bin/python"
mkdir -p "${PROJECT_ROOT}/logs"
cd "${PROJECT_ROOT}"
python -c 'from ours.common import assert_upstream; print(assert_upstream())'
if [[ "${1:-}" == "--resume-env" ]]; then
  # Documented environment-only repair; no source or model setting changes.
  "${PROJECT_PY}" -m ensurepip --upgrade
  "${PROJECT_PY}" -m pip install --upgrade pip==26.0.1
  "${PROJECT_PY}" -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
  "${PROJECT_PY}" -m pip install -e "${PROJECT_ROOT}/upstream/marigold-v2"
elif [[ $# -eq 0 ]]; then
  bash "${PROJECT_ROOT}/upstream/marigold-v2/setup/setup_env.sh" marigold-v2 cu128
else
  echo "Usage: bash ours/setup.sh [--resume-env]" >&2
  exit 2
fi
"${PROJECT_PY}" -m pip install --no-deps -e "${PROJECT_ROOT}"
"${PROJECT_PY}" -m pip check
"${PROJECT_PY}" -m pip freeze > "${PROJECT_ROOT}/requirements.lock.txt"
