# 예측 및 posterior 캐시

현재 실제 모델 cache는 **미생성**입니다. GPU 추론을 하지 않았습니다.

실행 후의 구조:

```text
cache/<run_id>/
├── run.json                         # 설정, seed, 커밋, 소스·모델 해시
└── <dataset>/<zero_based_index>/
    ├── image.json                   # split index/RGB 경로/입력 파일 SHA-256
    ├── posterior.npz                # 원 및 정규화 posterior 평균·분산
    ├── posterior_mean_prediction.npz
    └── temperature_<T>/
        ├── seed_2025.npz            # prediction_log, aligned_depth_m
        ├── ...
        ├── seed_2034.npz
        └── ensemble_raw_log_mean.npz
```

- `prediction_log`: `[H,W]` float32, 모델이 출력한 affine log-depth. 음수가 정상일 수 있습니다. m 단위 depth가 아닙니다.
- `aligned_depth_m`: `[H_eval,W_eval]` float32, 공식 GT 정렬·clipping 이후의 m 단위 depth. **GT를 이용했으므로 모델의 독립적 metric-depth 예측으로 재사용하지 않습니다.**
- `posterior_mean`, `posterior_variance`: `[1,C,1,h,w]` float32로 보관한 원 VAE posterior μ, σ². latent 해상도이며 RGB 픽셀 해상도가 아닙니다.
- `normalized_posterior_mean`, `normalized_posterior_variance`: 공식 latent normalization 이후의 통계.
- posterior 파일은 seed·temperature에 독립된 원 분포이며, 실제 sampling variance는 `T² × posterior_variance`입니다. mean/T=0의 원 posterior variance를 0으로 덮어쓰지 않습니다.

기본 파일에는 GT·mask 원본을 복제하지 않습니다. 공식 데이터 파일과 `image.json`의 hash를 함께 사용해 복원합니다. `aligned_depth_m`의 mask는 공식 evaluator가 재구성합니다. pickle 없이 `np.load(path, allow_pickle=False)`로 읽을 수 있습니다.
