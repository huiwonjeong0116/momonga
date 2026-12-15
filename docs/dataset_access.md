# Evaluation data access

The [main comparison](../results/README.md) uses NYUv2 and DIODE. The repository includes split lists and measurements. For inference or rescoring, obtain the RGB images and ground truth separately.

## Original access audit

On 1 December 2026 the team reviewed the [evaluation mirror linked by the official README](https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/). These entries describe the initial check. Availability and access terms may change.

| Dataset | Official image count | Observed access and project policy |
|---|---:|---|
| DIODE | 771 | [Public directory](https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/diode/), `diode_val.tar`, about 6 GB |
| ETH3D | 454 | [Public directory](https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/eth3d/), `eth3d.tar`, about 46 GB |
| NYUv2 | 654 | [Public directory](https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/nyuv2/), `nyu_labeled_extracted.tar`, about 1 GB |
| KITTI | 697 | The [provider](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction) required login. Automatic download is disabled. |
| ScanNet | 800 | The [provider](https://github.com/ScanNet/ScanNet/blob/master/README.md#scannet-data) required signed terms and institutional email. Automatic download is disabled. |

Review applicable terms before obtaining data. Stop if a download requires login, approval or agreement. The downloader excludes KITTI and ScanNet even with `--execute`. Avoid recursive downloads of the full mirror.

## Local layout

After [environment setup](reproduction.md), preview the download with `python main.py infer download-data nyuv2`. Append `--execute` to download and extract an eligible dataset. For data you already have permission to use, place the dataset directories under `assets/datasets/marigold_depth_eval/` or point `MARIGOLD_DEPTH_EVAL_DATASET_ROOT` to their parent.

Run `python main.py infer audit-data` to check RGB, depth and mask files and record missing paths in `manifests/data_audit.json`. Counts refer to nonempty split entries, including files without a trailing newline. See the [protocol](protocol.md) for split definitions.

The [model sources](../manifests/model_sources.json) record public checkpoint revisions. This depth evaluation does not require the gated DINOv3 or LayeredDepth-Syn options in `third_party/marigold-v2/scripts/download_assets.py:82–96`.
