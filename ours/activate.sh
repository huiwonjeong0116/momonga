#!/usr/bin/env bash
# Source this file from any working directory.
MARIGOLD_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CONDA_ENVS_PATH="${MARIGOLD_PROJECT_ROOT}/.conda/envs"
export CONDA_PKGS_DIRS="${MARIGOLD_PROJECT_ROOT}/.conda/pkgs"
export PIP_CACHE_DIR="${MARIGOLD_PROJECT_ROOT}/.cache/pip"
export HF_HOME="${MARIGOLD_PROJECT_ROOT}/.cache/huggingface"
export DEPTH_ASSETS_DIR="${MARIGOLD_PROJECT_ROOT}/assets"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${MARIGOLD_PROJECT_ROOT}/.conda/envs/marigold-v2"
