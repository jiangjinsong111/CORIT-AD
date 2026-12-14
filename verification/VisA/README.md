# VisA evaluation records

These records cover the five VisA runs with the truncated Wide-ResNet-50-2 backbone, 320 × 320 inputs and seeds 42–46. Each seed uses the same 2,162 test images across all six variants. The normal training split supplies separate reference and calibration sets. The [frozen configuration](../../configs/corit_v31_frozen.json) lists the selected parameters and the experiment digest.

## Check the results

From the repository root, run the following command with Python 3.9 or later.

```sh
python3 verification/VisA/verify.py
```

The script uses the Python standard library and saved scores. It requires no images, weights, GPU or network access. It checks file hashes and run coverage, verifies the conflict and risk calculations within float32 rounding tolerance, and recomputes all four metrics for each category and seed.

| Record | Contents |
| --- | --- |
| [Execution log](final_wrn50_visa.log) | Original stage header, backbone information, VisA lines and completion line from the final run. The header counts all 33 benchmark units. The excerpt covers the 12 VisA categories. |
| [Run records](run_records.csv) | Selected fields from 60 completion records, including split sizes, configuration, elapsed seconds and experiment digest. |
| [Image scores](scores/) | One CSV per seed with test labels and scores. A row number within each category replaces file paths. The same ordering is used for all five seeds. |
| [Category metrics](category_metrics.csv) | Selected columns from the archived metrics for 12 categories, 5 seeds and 6 variants. Rates are fractions. |
| [Results by seed](per_seed.csv) | Category means in percent and paired differences in percentage points, calculated before rounding. |
| [Five-seed summary](summary.csv) | Mean and sample standard deviation across the five seeds, in percent. |
| [Checksums](SHA256SUMS) | SHA-256 hashes for the files in this directory. |

## Scores and aggregation

The label is 1 for an anomaly and 0 for a normal image. Higher scores indicate stronger evidence of an anomaly. The columns `sel_app` and `sel_str` are the calibrated appearance and spatial context scores. Their mean is `sel_nocf`. The column `e_img_sel` records the multiplicative softplus conflict energy. The full model uses `sel_full = sel_nocf + 0.2 * e_img_sel`. The other two variants are the pooled 32-dimensional control (`def_full`) and 1% PatchCore (`pc1_k1_max`).

For each category, the script groups ties at the same threshold. It computes AUROC by trapezoidal integration and average precision by weighting precision by each increase in recall. TPR at 5% FPR is the highest TPR with FPR at most 5%. FPR at 90% TPR is the lowest FPR with TPR at least 90%. Lower values are better for the last metric. Each category has equal weight within a seed, and each seed has equal weight in the summary.

The original metric logs store fractions at full precision. The prediction files store each score independently as float32. The script uses the saved score columns for ranking. It compares all 1,440 recomputed category metrics to the recorded values with an absolute tolerance of 1e-10.
