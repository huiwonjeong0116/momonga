#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/17_더_빠른_구현_채택_후보/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# 시간과 정확도: 같은 실행 안에서 조건을 번갈아 측정 (메모리 약 70 GB)
run lat ours.mskim.latency_ab4 --n 50 --repeats 3
# 가장 빠른 설정의 NYU 평가용 654장 정확도, 640 입력 + 위치 130%와 함께 쓴 시간
run fast ours.mskim.fast_eval --n 50 --repeats 3
