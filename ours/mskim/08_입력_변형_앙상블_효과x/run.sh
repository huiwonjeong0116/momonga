#!/usr/bin/env bash
# 사용법: GPU=0 bash "ours/mskim/08_입력_변형_앙상블_효과x/run.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# 선택용: 단일 뷰
run sel_shift ours.mskim.explore3 --dataset nyuv2 --split train --n 100 --conditions res768,res768_s0-8,res768_s8-0,res768_s8-8,res768_s4-4,res768_s0-0,res768_fs8-8,res768_flip
$PY -m ours.mskim.ensemble2 --dataset nyuv2 --split train "$RUN" --ref res768 --exprs "res768;mean(res768+res768_s0-8+res768_s8-0+res768_s8-8);mean(res768+res768_flip+res768_s8-8+res768_fs8-8)"
run sel_photo_nyu ours.mskim.explore4 --dataset nyuv2 --split train --n 100 --conditions res768,res768_flip,res768_gam07,res768_gam08,res768_gam12,res768_gam14,res768_gray,res768_usm,res768_acon,res768_crop90,res768_vflip,res768_nz5-0,res768_nz5-1,res768_nz15-0,res768_nz15-1,res768_nz30-0,res768_nz30-1
$PY -m ours.mskim.cond_table "$RUN" --ref res768
$PY -m ours.mskim.ensemble2 --dataset nyuv2 --split train "$RUN" --ref res768 --exprs "res768;mean(res768+res768_flip);mean(res768+res768_gam08+res768_gam12);mean(res768+res768_flip+res768_gam08+res768_gam12);mean(res768+res768_flip+res768_acon);mean(res768+res768_flip+res768_gray);mean(res768+res768_flip+res768_usm);mean(res768+res768_flip+res768_nz5-0+res768_nz5-1);mean(res768_crop90+res768_flip)"
run_diode sel_photo_diode ours.mskim.explore4 --dataset diode --split dev --dev-n 100 --conditions res1024,res1024_flip,res1024_gam07,res1024_gam08,res1024_gam12,res1024_gam14,res1024_gray,res1024_usm,res1024_acon,res1024_crop90,res1024_vflip,res1024_nz5-0,res1024_nz5-1,res1024_nz15-0,res1024_nz15-1,res1024_nz30-0,res1024_nz30-1
$PY -m ours.mskim.cond_table "$RUN" --ref res1024
run sel_geo_nyu ours.mskim.explore5 --dataset nyuv2 --split train --n 100 --conditions res768,res768_flip,res768_blur5,res768_blur7,res768_blur10,res768_blur15,res768_pad16,res768_pad32,res768_pad64,res768_pad96,res768_ar112,res768_ar88,res768_ar125,res768_rot5,res768_rotm5,res768_rot3,res768_rotm3,res768_bfill,res768_bcrop
$PY -m ours.mskim.cond_table "$RUN" --ref res768
$PY -m ours.mskim.ensemble2 --dataset nyuv2 --split train "$RUN" --ref "mean(res768+res768_flip)" --exprs "mean(res768+res768_flip);mean(res768+res768_flip+res768_pad16);mean(res768+res768_flip+res768_ar112);mean(res768+res768_flip+res768_pad16+res768_ar112);mean(res768+res768_flip+res768_blur7);mean(res768+res768_flip+res768_bcrop)"
run_diode sel_geo_diode ours.mskim.explore5 --dataset diode --split dev --dev-n 100 --conditions res1024,res1024_flip,res1024_blur5,res1024_blur7,res1024_blur10,res1024_blur15,res1024_pad16,res1024_pad32,res1024_pad64,res1024_pad96,res1024_ar112,res1024_ar88,res1024_ar125,res1024_rot5,res1024_rotm5,res1024_rot3,res1024_rotm3
$PY -m ours.mskim.cond_table "$RUN" --ref res1024
diode $PY -m ours.mskim.ensemble2 --dataset diode --split test --indices "$SPLITS/diode_dev100.txt" "$RUN" --ref "mean(res1024+res1024_flip)" --exprs "mean(res1024+res1024_flip);mean(res1024+res1024_flip+res1024_pad16);mean(res1024+res1024_flip+res1024_ar112);mean(res1024+res1024_flip+res1024_pad16+res1024_ar112)"

# 평가용: 반전 + 패딩 16, 반전 + 가로 112%
run test_nyu ours.mskim.explore5 --dataset nyuv2 --split test --n 654 --conditions res768,res768_flip,res768_pad16,res768_ar112
NYU_RUN=$RUN
run_diode test_diode ours.mskim.explore5 --dataset diode --split rest --dev-n 100 --conditions res1024,res1024_flip,res1024_pad16,res1024_ar112
# best_table2.py는 Baseline 실행 폴더 이름이 코드에 적혀 있다 (README의 주의 참고)
$PY -m ours.mskim.best_table2 --nyu-run "$NYU_RUN" --diode-run "$RUN"
