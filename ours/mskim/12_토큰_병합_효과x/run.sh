#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/12_토큰_병합_효과x/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

run sel ours.mskim.screen --quant 4bit --split train --n 100 --conditions mean,res768,res768_tome25_b10-49,res768_tome50_b10-49,res768_tome70_b10-49,res768_tome50_b5-54,res768_tome50_b15-44,res768_tome50_b20-39
$PY -m ours.mskim.analyze "$RUN" --ref res768
