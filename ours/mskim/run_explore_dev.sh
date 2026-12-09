#!/bin/bash
# Selection runs for explore2.py: NYU train 100, then DIODE dev 100 (GPU = $1).
cd /home/shared/marigold-v2-baseline
export PATH="$HOME/.local/bin:$PATH:$PWD/.conda/envs/marigold-v2/bin" HF_HOME=$PWD/.cache/huggingface HF_HUB_OFFLINE=1 \
  DEPTH_ASSETS_DIR=$PWD/assets CUBLAS_WORKSPACE_CONFIG=:4096:8 MARIGOLD_RUN_OWNER=mskim CUDA_VISIBLE_DEVICES=$1 \
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
NYU=res768,res768_flip,res640,res640_flip,res704,res832,res896,res896_flip,res1024
NYU=$NYU,res768_t300,res768_t400,res768_t450,res768_t550,res768_t600,res768_t700
NYU=$NYU,res768_ctx1,res768_ctx2,res768_ctx3,res768_ctx4,res768_ctx5,res768_ctx6,res768_ctx7,res768_txt
NYU=$NYU,tile960_2x2,tile1152_2x2,tile1152_3x3,tile1536_3x3
deeplearning -u -m ours.mskim.explore2 --dataset nyuv2 --split train --n 100 --conditions $NYU > logs/mskim/explore_nyu_train100.log 2>&1 || exit 1
DIO=res768,res768_flip,res896,res896_flip,res1024,res1024_flip,res1152,res1280,res1536
DIO=$DIO,tile1024_2x2,tile1280_3x3,tile1536_3x3
MARIGOLD_DEPTH_EVAL_DATASET_ROOT=$PWD/cache/mskim/data deeplearning -u -m ours.mskim.explore2 --dataset diode --split dev --dev-n 100 --conditions $DIO > logs/mskim/explore_diode_dev100.log 2>&1
