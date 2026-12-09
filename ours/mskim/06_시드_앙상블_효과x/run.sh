#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/06_시드_앙상블_효과x/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# 공통 코드의 실험이다. verify-parity 통과 기록이 있어야 실행된다 (ours/README.md 4절)
$PY -m ours.cli select
$PY -m ours.cli variability --datasets nyuv2
