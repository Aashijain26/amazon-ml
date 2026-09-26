# Amazon ML Challenge - Entity Matching Leaderboard Submission

This repository contains the verified test leaderboard submission files for the Amazon ML Challenge.

## Output Files

- `output/matching_results.tsv` (51.47 MB): Predicted entity matches for all 1,732,544 test Source 1 entities.
- `output/candidate_pairs.tsv` (123.39 MB, Git LFS): Evaluated candidate entity pairs for all 1,732,544 test Source 1 entities.

## Validation Status

- Validated using `utils/validate_submission.py`.
- **Result**: ALL VALIDATION CHECKS PASSED.
  - Exactly 1,732,544 test Source 1 entities formatted with valid headers.
  - Every predicted match strictly exists in candidate pairs.
  - Total candidate pairs: 8,294,211.
  - Total predicted matches: 2,411,004.
  - Zero-match entities: 559,304 (32.28%).

## Pipeline Implementation

- `src/fast_leaderboard_submission.py`: High-speed, precision-focused inference pipeline supporting all countries (US, India, France, etc.) in ~9.8 minutes.
