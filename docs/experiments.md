# 실험 번호로 코드 찾기

기존 실험 폴더 50개의 제목과 관련 모듈을 모았다. 번호는 각 팀원의 원래 순서다. 제목에 적힌 채택 여부는 **각 탐색 시점**의 판단이다. 최종 비교에는 분석 32의 동일 구현 측정치를 사용한다.

기존 실행 파일에는 서버 설정, 여러 GPU 작업의 예약, 실험별 경로가 섞여 있어 이 목록에서는 계산을 담당한 모듈에 바로 연결했다. 예전 중간 캐시가 필요한 모듈도 있다. 독립 실행 절차는 [첫 화면](../README.md)을 따른다.

## 분석과 검증 · hwjeong → methods/analysis

| 번호 | 원래 실험명 | 관련 모듈 |
|---|---|---|
| 01 | 첫 실행 기준 확보 완료 | [`run`](../methods/analysis/pilot/run.py) |
| 02 | VAE 시드 변동성 효과 작음 | [`run`](../methods/analysis/pilot/run.py) |
| 03 | 야간 탐색 큐 NYU만 완료 | [`night_experiments`](../methods/analysis/pilot/night_experiments.py) |
| 04 | DIODE 역광 플레어 검수 1차 | [`diode_lighting_review`](../methods/analysis/outdoor/diode_lighting_review.py) |
| 05 | 실외 scan 단위 재채점 1단계 단독 기각 | [`outdoor_rescore`](../methods/analysis/outdoor/outdoor_rescore.py), [`outdoor_scan_ci`](../methods/analysis/outdoor/outdoor_scan_ci.py) |
| 06 | 앙상블 이득 예측 검증 부분 확인 | [`ensemble_gain`](../methods/analysis/ensemble/ensemble_gain.py), [`ensemble_gain_check`](../methods/analysis/ensemble/ensemble_gain_check.py) |
| 07 | 가중 평균 선택 상한 고정 가중치 효과x | [`weight_bound`](../methods/analysis/selection/weight_bound.py), [`weight_bound_groups`](../methods/analysis/selection/weight_bound_groups.py) |
| 08 | 버려진 변형 오차 상관 측정 후보 1개 | [`variant_diversity`](../methods/analysis/ensemble/variant_diversity.py) |
| 09 | 2단계 1단계반전 쌍 최소제곱 통과 공식 실외x | [`pair_check`](../methods/analysis/ensemble/pair_check.py) |
| 10 | 공식 정렬 안정성 DIODE 씨앗 흔들림 큼 | [`ransac_stability`](../methods/analysis/diagnostics/ransac_stability.py) |
| 11 | 같은 시간 비교 저장된 예측 작은 두번 근거 없음 | [`equal_time`](../methods/analysis/comparisons/equal_time.py) |
| 12 | 정렬 흔들림 원인 2회 시도 후 멈춤 | [`ransac_cause`](../methods/analysis/diagnostics/ransac_cause.py) |
| 13 | 최종 표 통일 재채점 NYU 일관 실외는 s1flip만 | [`final_table`](../methods/analysis/comparisons/final_table.py) |
| 14 | 남는 오차 분석 공통 영역단위 오차 | [`residual_error`](../methods/analysis/diagnostics/residual_error.py) |
| 15 | 비대칭 쌍 두번째만 작게 후보 NYU640위치130 DIODE640 | [`explore9`](../methods/inference/variants/explore9.py) |
| 16 | 비대칭 쌍 평가용 확인과 시간 DIODE 통과 NYU는 512가중치로 목표 안 | [`explore9`](../methods/inference/variants/explore9.py), [`pair_latency`](../methods/analysis/timing/pair_latency.py), [`asym_eval`](../methods/analysis/selection/asym_eval.py) |
| 17 | DIODE 프롬프트 오차 상관 0.98이상 탐색 제외 확정 | [`explore2`](../methods/inference/augmentation/explore2.py), [`prompt_diode`](../methods/analysis/outdoor/prompt_diode.py) |
| 18 | 세번째 구성원 작은 추론 추가 효과x 쌍이 상한 | [`explore9`](../methods/inference/variants/explore9.py), [`third_member`](../methods/analysis/ensemble/third_member.py) |
| 19 | 깊이 범위 양끝 보정 효과x 악화 | [`range_correction`](../methods/analysis/diagnostics/range_correction.py) |
| 20 | 출력 포화 진단 오차의 4퍼센트뿐 | [`saturation`](../methods/analysis/diagnostics/saturation.py) |
| 21 | 다른 출력형식 체크포인트 변환해도 효과x | [`other_ckpt`](../methods/analysis/diagnostics/other_ckpt.py) |
| 22 | 비대칭 쌍 합치는 방식 작은 예측은 가중치 낮추기 저주파 효과x | [`asym_fusion`](../methods/analysis/selection/asym_fusion.py) |
| 23 | 두번째 예측 위치 인코딩 통일 130은 실외x 120이 공통 후보 | [`explore9`](../methods/inference/variants/explore9.py), [`unified_second`](../methods/analysis/ensemble/unified_second.py) |
| 24 | 가중치를 공식으로 정하기 식과 측정 일치 | [`asym_fusion`](../methods/analysis/selection/asym_fusion.py), [`weight_formula`](../methods/analysis/selection/weight_formula.py) |
| 25 | 두 숫자 법칙 통합 검증 설명은 통과 평가용 순위 예측은 실패 | [`two_number_law`](../methods/analysis/correlation/two_number_law.py), [`law_figure`](../methods/analysis/correlation/law_figure.py) |
| 26 | 평가용 안에서 두 숫자 법칙 식은 통과 DIODE는 보정 장수 부족 | [`eval_law`](../methods/analysis/correlation/eval_law.py) |
| 27 | 식과 측정 사이 단계별 분해 예측 모두 실패 차이는 제곱평균과 절댓값평균 사이 | [`law_gap`](../methods/analysis/correlation/law_gap.py) |
| 28 | 보통 픽셀 기준 상관 방향은 확인 크기는 지나침 기존 정의 유지 | [`robust_rho`](../methods/analysis/correlation/robust_rho.py) |
| 29 | 쌍 시간 직접 측정 DIODE 목표 안 NYU는 GPU 부하에 따라 초과 | [`pair_latency_fast`](../methods/analysis/timing/pair_latency_fast.py) |
| 30 | 최종 표 유의성 검정 NYU 유의 DIODE는 개선 확인 못함 | [`final_significance`](../methods/analysis/comparisons/final_significance.py) |
| 31 | 쌍 시간 재측정 반복9회 NYU512쌍 경합없으면 76퍼센트 부하에서는 경계 | [`pair_latency_fast`](../methods/analysis/timing/pair_latency_fast.py) |
| 32 | 가속 구현 전체 평가셋 NYU 재현 쌍 시간 목표 안 DIODE는 공식채점 악화 | [`pair_latency_fast`](../methods/analysis/timing/pair_latency_fast.py), [`pair_latency_fast_summary`](../methods/analysis/timing/pair_latency_fast_summary.py), [`fast_full_score`](../methods/analysis/fast_full_score.py) |

## 추론과 가속 · mskim → methods/inference

| 번호 | 원래 실험명 | 관련 모듈 |
|---|---|---|
| 01 | 입력 크기 768 채택 후보 | [`screen`](../methods/inference/screen.py), [`analyze`](../methods/inference/tables/analyze.py), [`explore2`](../methods/inference/augmentation/explore2.py), [`cond_table`](../methods/inference/tables/cond_table.py) |
| 02 | 빠른 구현 채택 후보 | [`predeq_check`](../methods/inference/acceleration/predeq_check.py), [`latency_ab`](../methods/inference/timing/latency_ab.py), [`screen`](../methods/inference/screen.py), [`analyze`](../methods/inference/tables/analyze.py) |
| 03 | 반전 TTA 채택 후보 | [`explore4`](../methods/inference/augmentation/explore4.py), [`ensemble2`](../methods/inference/fusion/ensemble2.py), [`explore3`](../methods/inference/augmentation/explore3.py), [`latency_flip`](../methods/inference/timing/latency_flip.py), [`batch_check`](../methods/inference/timing/batch_check.py) |
| 04 | 다중 해상도 앙상블 일부에서 이득 | [`explore2`](../methods/inference/augmentation/explore2.py), [`ensemble2`](../methods/inference/fusion/ensemble2.py), [`explore3`](../methods/inference/augmentation/explore3.py) |
| 05 | 실외 실패 분석 게이트 효과x | [`explore3`](../methods/inference/augmentation/explore3.py), [`outdoor_analysis`](../methods/inference/outdoor/outdoor_analysis.py), [`flip_gate`](../methods/inference/fusion/flip_gate.py) |
| 06 | 시드 앙상블 효과x | [`experiments`](../methods/experiments.py) |
| 07 | 어려운 이미지 추가추론 효과x | [`explore2`](../methods/inference/augmentation/explore2.py), [`adaptive`](../methods/inference/fusion/adaptive.py) |
| 08 | 입력 변형 앙상블 효과x | [`explore3`](../methods/inference/augmentation/explore3.py), [`ensemble2`](../methods/inference/fusion/ensemble2.py), [`explore4`](../methods/inference/augmentation/explore4.py), [`cond_table`](../methods/inference/tables/cond_table.py), [`explore5`](../methods/inference/augmentation/explore5.py), [`best_table2`](../methods/inference/tables/best_table2.py) |
| 09 | 추론 설정 변경 효과x | [`explore2`](../methods/inference/augmentation/explore2.py), [`cond_table`](../methods/inference/tables/cond_table.py), [`explore5`](../methods/inference/augmentation/explore5.py), [`explore6`](../methods/inference/augmentation/explore6.py) |
| 10 | 가이던스 3종 효과x | [`explore4`](../methods/inference/augmentation/explore4.py), [`cond_table`](../methods/inference/tables/cond_table.py), [`explore5`](../methods/inference/augmentation/explore5.py), [`explore6`](../methods/inference/augmentation/explore6.py) |
| 11 | 타일 고해상도 효과x | [`explore2`](../methods/inference/augmentation/explore2.py), [`cond_table`](../methods/inference/tables/cond_table.py) |
| 12 | 토큰 병합 효과x | [`screen`](../methods/inference/screen.py), [`analyze`](../methods/inference/tables/analyze.py) |
| 13 | 후처리 효과x | [`explore2`](../methods/inference/augmentation/explore2.py), [`posthoc`](../methods/inference/fusion/posthoc.py) |
| 14 | 위치 인코딩 늘리기 채택 후보 | [`explore7`](../methods/inference/variants/explore7.py), [`cond_table`](../methods/inference/tables/cond_table.py) |
| 15 | 어텐션 온도 효과x | [`explore7`](../methods/inference/variants/explore7.py), [`cond_table`](../methods/inference/tables/cond_table.py) |
| 16 | 1단계 체크포인트 섞기 일부에서 이득 | [`explore8`](../methods/inference/variants/explore8.py), [`stage_table`](../methods/inference/tables/stage_table.py), [`best_table3`](../methods/inference/tables/best_table3.py) |
| 17 | 더 빠른 구현 채택 후보 | [`latency_ab4`](../methods/inference/timing/latency_ab4.py), [`fast_eval`](../methods/inference/acceleration/fast_eval.py) |
| 99 | 최종 표 | [`best_table`](../methods/inference/tables/best_table.py), [`best_table2`](../methods/inference/tables/best_table2.py) |

