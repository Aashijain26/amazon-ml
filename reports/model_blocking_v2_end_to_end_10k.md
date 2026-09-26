# Blocking V2 End-to-End Experiment Report (10,000-Row Sample)

## 1. Executive Summary: Head-to-Head Comparison

| Metric | OLD (Baseline Blocking + Model V2) | NEW (Blocking V2 Hybrid 5K + Model V2) | Delta |
|---|---|---|---|
| **Blocking Candidate Recall** | **80.57%** | **86.92%** | **+6.35%** |
| **Macro F0.5** | **0.7789** | **0.7960** | **+0.0171** |
| **Best Threshold** | 0.565 | 0.65 | +0.085 |
| **Macro Precision** | 0.8431 | 0.8516 | +0.0085 |
| **Macro Recall** | 0.6585 | 0.7070 | +0.0485 |
| **Micro Precision** | 91.42% | 89.50% | -1.92% |
| **Total Predicted Pairs** | 4,909 | 5,436 | +527 |
| **True Positives (TP)** | 4,488 | 4,865 | +377 |
| **False Positives (FP)** | 421 | 571 | +150 |
| **Val Candidate GT Available** | 5,518 | 6,016 | +498 |

> **VERDICT**: Blocking V2 + Model V2 **IMPROVED** performance.
> Macro F0.5: **0.7960** vs baseline **0.7789** (delta: **+0.0171**).

---

## 2. Candidate Population

| Component | Rows |
|---|---|
| Baseline Features (S2+S3) | 7,830,753 |
| V2 Recovery Features (S2+S3) | 274,289 |
| Combined (pre-dedup) | 8,105,042 |
| Combined (post-dedup) | 8,066,441 |
| Duplicates Removed | 38,601 |
| Total Positive Labels | 30,329 / 34,571 (87.73%) |

---

## 3. Recovered Ground Truth Analysis (Validation Set Only)

| Metric | Value |
|---|---|
| New candidate pairs (val) | 43,783 |
| New GT pairs available | 498 |
| New GT predicted (TP) | 370 |
| New GT missed (FN) | 128 |
| Recovery rate | 74.30% |

---

## 4. Threshold Search Grid

| Threshold | Macro F0.5 | Macro P | Macro R | Micro P | TP | FP | Total Preds |
|---|---|---|---|---|---|---|---|
| 0.2 | 0.7447 | 0.7627 | 0.7655 | 75.59% | 5,375 | 1,736 | 7,111 |
| 0.3 | 0.7611 | 0.7868 | 0.7559 | 77.90% | 5,258 | 1,492 | 6,750 |
| 0.4 | 0.7643 | 0.7943 | 0.7464 | 79.14% | 5,164 | 1,361 | 6,525 |
| 0.5 | 0.7692 | 0.8059 | 0.7322 | 80.90% | 5,061 | 1,195 | 6,256 |
| 0.55 | 0.7931 | 0.8406 | 0.7237 | 87.68% | 4,995 | 702 | 5,697 |
| 0.57 | 0.7948 | 0.8445 | 0.7208 | 88.21% | 4,966 | 664 | 5,630 |
| 0.578 | 0.7948 | 0.8455 | 0.7189 | 88.36% | 4,951 | 652 | 5,603 |
| 0.586 | 0.7950 | 0.8459 | 0.7181 | 88.48% | 4,944 | 644 | 5,588 |
| 0.594 | 0.7951 | 0.8465 | 0.7170 | 88.62% | 4,935 | 634 | 5,569 |
| 0.6 | 0.7951 | 0.8473 | 0.7150 | 88.73% | 4,921 | 625 | 5,546 |
| 0.602 | 0.7944 | 0.8468 | 0.7142 | 88.74% | 4,918 | 624 | 5,542 |
| 0.61 | 0.7946 | 0.8479 | 0.7124 | 88.87% | 4,904 | 614 | 5,518 |
| 0.618 | 0.7957 | 0.8495 | 0.7117 | 89.04% | 4,899 | 603 | 5,502 |
| 0.626 | 0.7951 | 0.8496 | 0.7095 | 89.06% | 4,884 | 600 | 5,484 |
| 0.634 | 0.7952 | 0.8501 | 0.7087 | 89.15% | 4,879 | 594 | 5,473 |
| 0.642 | 0.7956 | 0.8508 | 0.7083 | 89.27% | 4,875 | 586 | 5,461 |
| **0.65** | **0.7960** | 0.8516 | 0.7070 | 89.50% | 4,865 | 571 | 5,436 |
| 0.658 | 0.7954 | 0.8514 | 0.7054 | 89.53% | 4,850 | 567 | 5,417 |
| 0.666 | 0.7955 | 0.8523 | 0.7039 | 89.63% | 4,838 | 560 | 5,398 |
| 0.674 | 0.7951 | 0.8525 | 0.7020 | 89.83% | 4,829 | 547 | 5,376 |
| 0.682 | 0.7955 | 0.8540 | 0.7005 | 90.06% | 4,818 | 532 | 5,350 |
| 0.69 | 0.7957 | 0.8546 | 0.6997 | 90.13% | 4,811 | 527 | 5,338 |
| 0.698 | 0.7959 | 0.8555 | 0.6983 | 90.30% | 4,801 | 516 | 5,317 |
| 0.7 | 0.7958 | 0.8554 | 0.6979 | 90.31% | 4,798 | 515 | 5,313 |
| 0.706 | 0.7959 | 0.8560 | 0.6973 | 90.40% | 4,792 | 509 | 5,301 |
| 0.714 | 0.7960 | 0.8565 | 0.6960 | 90.52% | 4,782 | 501 | 5,283 |
| 0.722 | 0.7953 | 0.8564 | 0.6935 | 90.58% | 4,768 | 496 | 5,264 |
| 0.73 | 0.7947 | 0.8567 | 0.6917 | 90.73% | 4,758 | 486 | 5,244 |
| 0.8 | 0.7951 | 0.8617 | 0.6813 | 91.66% | 4,659 | 424 | 5,083 |
| 0.9 | 0.7949 | 0.8716 | 0.6591 | 94.47% | 4,458 | 261 | 4,719 |
| 0.95 | 0.7884 | 0.8785 | 0.6295 | 96.28% | 4,223 | 163 | 4,386 |
| 0.99 | 0.7443 | 0.8574 | 0.5594 | 97.75% | 3,698 | 85 | 3,783 |

---

## 5. Top 15 Features by Information Gain

| Rank | Feature Name | Gain Share (%) |
|---|---|---|
| 1 | `base_prob` | 80.82% |
| 2 | `address_token_containment_cand_in_s1` | 4.17% |
| 3 | `character_3gram_jaccard` | 2.01% |
| 4 | `number_of_name_tokens_S1` | 1.63% |
| 5 | `cand_rank_s1` | 1.40% |
| 6 | `cand_rank_source` | 1.26% |
| 7 | `normalized_name_token_jaccard` | 0.88% |
| 8 | `name_sim_mult_numeric_overlap` | 0.77% |
| 9 | `number_of_name_tokens_candidate` | 0.75% |
| 10 | `name_token_containment_cand_in_s1` | 0.58% |
| 11 | `name_containment_mult_addr_containment` | 0.57% |
| 12 | `addr_sim_mult_numeric_overlap` | 0.53% |
| 13 | `s1_cand_count` | 0.44% |
| 14 | `normalized_name_char_similarity` | 0.36% |
| 15 | `name_length_difference` | 0.34% |

---

## 6. Model Diagnostics

| Metric | Value |
|---|---|
| ROC-AUC | 0.99467 |
| PR-AUC | 0.91228 |
| LogLoss | 0.00409 |
| Best Iteration | 72 |
| Training Time | 135.25s |

---

## 7. Resource Utilization

- **Model**: `models/matcher_blocking_v2_10k.txt`
- **Predictions**: `reports/model_blocking_v2_validation_predictions_10k.parquet`
- **Thresholds**: `reports/model_blocking_v2_threshold_results_10k.csv`
- **Peak RAM**: 2892.9 MB
- **Free Disk**: 4.46 GB
- **Total Runtime**: 11.92 minutes
