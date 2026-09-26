# Feature Generation Report: 10,000-Row Sample

## Executive Summary
Feature generation has successfully processed the deterministic 10,000 S1 validation sample against Source 2 and Source 3 using the strictly safe final composite blocking rules. All candidate pairs have been extracted, enriched with 24 pairwise similarity and metadata features, labeled against exact ground-truth entity IDs, and saved as compressed Parquet files.

---

## 1. Candidate & Label Volumes

| Metric | Source 2 (S2) | Source 3 (S3) | Total Combined |
|---|---|---|---|
| **Candidate Rows** | **3,856,562** | **3,974,191** | **7,830,753** |
| **Positive Labels (Matches, label=1)** | **13,256** | **14,598** | **27,854** |
| **Negative Labels (Non-matches, label=0)** | **3,843,306** | **3,959,593** | **7,802,899** |
| **Positive Rate** | **0.344%** | **0.367%** | **0.356%** |
| **Recalled True Matches / Total GT** | 13,256 / 16,653 (79.60%) | 14,598 / 17,918 (81.47%) | 27,854 / 34,571 (**80.57%**) |

---

## 2. Feature Schema & Column Definitions

A total of **30 columns** are stored in each Parquet dataset:

| # | Column Name | Type | Description |
|---|---|---|---|
| 1 | `source1_entity_id` | VARCHAR | S1 entity identifier |
| 2 | `candidate_entity_id` | VARCHAR | S2/S3 matched candidate identifier |
| 3 | `label` | INT32 | Ground truth label (1 if exact pair in ground truth, else 0) |
| 4 | `normalized_name_exact` | INT32 | Exact equality between normalized business names |
| 5 | `normalized_name_char_similarity` | DOUBLE | Levenshtein-based character edit similarity in [0, 1] |
| 6 | `normalized_name_token_jaccard` | DOUBLE | Token Jaccard overlap of business names in [0, 1] |
| 7 | `normalized_name_token_overlap_count` | INT64 | Absolute count of intersecting name tokens |
| 8 | `normalized_name_token_containment` | DOUBLE | Containment ratio: intersection / min(tokens_s1, tokens_cand) |
| 9 | `name_length_difference` | INT64 | Absolute character length difference |
| 10 | `name_length_ratio` | DOUBLE | Ratio: min(len1, len2) / max(len1, len2) |
| 11 | `character_3gram_jaccard` | DOUBLE | Character 3-gram Jaccard similarity |
| 12 | `s1_has_address` | INT32 | Indicator: 1 if S1 address present, else 0 |
| 13 | `candidate_has_address` | INT32 | Indicator: 1 if candidate address present, else 0 |
| 14 | `both_have_address` | INT32 | Indicator: 1 if both addresses non-empty |
| 15 | `normalized_address_exact` | INT32 | Exact equality between normalized addresses |
| 16 | `normalized_address_char_similarity` | DOUBLE | Levenshtein character similarity between addresses |
| 17 | `normalized_address_token_jaccard` | DOUBLE | Token Jaccard overlap of addresses |
| 18 | `normalized_address_token_overlap_count` | INT64 | Absolute count of intersecting address tokens |
| 19 | `normalized_address_token_containment` | DOUBLE | Address token containment ratio |
| 20 | `address_numeric_overlap` | INT32 | Indicator: 1 if shared numeric tokens in address |
| 21 | `address_numeric_overlap_count` | INT64 | Count of shared numeric tokens |
| 22 | `address_length_difference` | INT64 | Absolute address length difference (-1 if missing) |
| 23 | `address_length_ratio` | DOUBLE | Ratio of address lengths |
| 24 | `country_match` | INT32 | Indicator: 1 if country strings match |
| 25 | `country_pair` | VARCHAR | Categorical country pair (e.g. `US_US`, `India_India`) |
| 26 | `source` | VARCHAR | Candidate source partition (`S2` or `S3`) |
| 27 | `number_of_name_tokens_S1` | INT64 | Token count in S1 name |
| 28 | `number_of_name_tokens_candidate` | INT64 | Token count in candidate name |
| 29 | `number_of_address_tokens_S1` | INT64 | Token count in S1 address |
| 30 | `number_of_address_tokens_candidate` | INT64 | Token count in candidate address |

---

## 3. Key Similarity Feature Distributions

| Feature | Partition | Min | Median | P95 | Max |
|---|---|---|---|---|---|
| **normalized_name_char_similarity** | S2 | 0.0000 | 0.3333 | 0.6667 | 1.0000 |
| | S3 | 0.0000 | 0.3250 | 0.6538 | 1.0000 |
| **normalized_address_char_similarity** | S2 | 0.0000 | 0.1881 | 0.4186 | 0.9804 |
| | S3 | 0.0000 | 0.1700 | 0.3710 | 0.9787 |

---

## 4. Quality & Resource Auditing

- **Missing-Value Rates**: **0.00%** (0 NULLs / NaNs across all columns; missing addresses handled cleanly via dedicated indicators).
- **Target Leakage**: **None**. Labels were constructed exclusively via exact match against `train_ground_truth.tsv` entity ID pairs.
- **S2 Parquet Output**: `reports/features_10k_s2.parquet` (**56.43 MB**, 3,856,562 rows)
- **S3 Parquet Output**: `reports/features_10k_s3.parquet` (**57.80 MB**, 3,974,191 rows)
- **Total Parquet Disk Usage**: **114.22 MB**
- **Remaining C: Disk Space**: **5.85 GB**
- **Peak RAM**: **2,023.9 MB** (well within available host memory)
- **Total Pipeline Runtime**: **38.82 minutes**
