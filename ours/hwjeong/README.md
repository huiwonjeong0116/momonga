# hwjeong: 첫 GPU 실행과 공통 기준 확보

GPU 0 사용은 사용자가 승인했습니다. 공통 API와 공식 코드를 재사용하며 모델을 학습하지 않습니다.

실제 GPU에서 완료한 첫 파이프라인의 검사·정확도·캐시 위치는 [first_run.md](first_run.md)에 정리했습니다.

```bash
cd /home/shared/marigold-v2-baseline
source ours/activate.sh
export CUDA_VISIBLE_DEVICES=0
export MARIGOLD_RUN_OWNER=hwjeong
python -m ours.cli download-models --execute
python -m ours.cli download-data nyuv2 --execute
python -m ours.cli index-assets
python -m ours.cli audit-data
python -m ours.hwjeong.run smoke
python -m ours.hwjeong.run baseline
python -m ours.hwjeong.run parity --baseline-run results/runs/hwjeong/baseline_<stamp>
python -m ours.hwjeong.run variability
```

각 단계가 성공했을 때 다음 명령으로 진행합니다. 실패한 공식 실험의 설정이나 코드를 임의로 바꾸지 않습니다. 전체 baseline/parity 성공 전 variability는 차단됩니다.

모델·데이터 준비와 `index-assets`를 마친 뒤 전체 단계를 순서대로 실행하려면 `bash ours/hwjeong/pipeline.sh`를 사용합니다. 어느 단계든 실패하면 즉시 중단합니다.

이미 실행 중인 모델 다운로드가 끝난 뒤 자동으로 이어가려면, NYUv2 준비를 마치고 `bash ours/hwjeong/after_download.sh <다운로드_PID>`를 실행합니다. 모든 모델의 크기와 공개 LFS SHA-256을 검증한 뒤 위 pipeline을 실행합니다. 준비나 실행이 실패하면 중단합니다. 현재 작업 상태는 `logs/hwjeong/job_status.txt`, 통합 로그는 `logs/hwjeong/automatic_pipeline.log`에서 확인합니다.

`smoke`는 고정된 NYUv2 선택 목록 첫 이미지 한 장으로 실행합니다. 공식 원본 graph와 공통 API가 동일 seed에서 일치하는지 검사하고, sample 3개·같은 seed 반복·mean 2개를 생성합니다. 개별 예측 및 3개 평균의 공식 지표, posterior 통계, 호출 시간과 NFE를 저장합니다. 이 결과는 전체 baseline이 아니며 최상위 baseline.csv에 넣지 않습니다.

- 개인 실행 기록: `results/runs/hwjeong/<stage>_<stamp>/`
- smoke 예측·posterior: `cache/hwjeong/<run_id>/`
- 준비 및 실행 로그: `logs/hwjeong/`
- 실행 당시 하위 개인 폴더 소스도 `source/ours/`에 재귀적으로 복사됩니다.
- baseline/variability의 공통 요약 파일은 기존 구현대로 최근 성공 실행으로 갱신됩니다. 병렬 실행 시 각 run 폴더의 원본을 기준으로 사용하세요.

다운로드 속도 문제로 NYUv2에 aria2 구간 다운로드를 사용할 경우에도 공식 README의 동일 URL만 사용하고, 최종 archive 해시와 split 파일 수를 확인합니다. GPU 실험의 해상도·정밀도·정렬 설정에는 영향을 주지 않습니다.

2026-12-01 준비 기록: 최초 이어받기 아카이브는 파일 내부가 공식 split과 일치하지 않아 사용하지 않았습니다. 새 파일로 다시 다운로드한 뒤 654장에 필요한 1,962개 파일을 모두 확인했습니다. 실패 파일은 `*.failed-integrity.tar`로 격리했고, 성공 파일의 SHA-256은 `manifests/download_nyuv2.json`에 기록했습니다. 첫 검사 이미지의 고정 split 인덱스는 103입니다.
