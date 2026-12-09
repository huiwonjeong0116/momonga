#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/02_빠른_구현_채택_후보/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

run check ours.mskim.predeq_check --n 3 --res 640,768
# 시간: 같은 GPU에서 조건을 번갈아 측정. 첫 조건이 기준
run lat1 ours.mskim.latency_ab --split test --n 50 --repeats 3
run lat2 ours.mskim.latency_ab --split test --n 50 --repeats 3 --conds predeq:mean,predeqc:mean,predeqc:res768,predeq:res768
run lat3 ours.mskim.latency_ab --split test --n 50 --repeats 3 --conds nf4:official_s2025,nf4:mean,predeqc:res768,predeqc:mean
# 정확도: NYU 평가용 654장
run test_nyu ours.mskim.screen --quant predeqc --split test --n 654 --conditions mean,res768
$PY -m ours.mskim.analyze "$RUN" --ref mean
