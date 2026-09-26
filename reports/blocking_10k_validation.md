# 10,000-Row Validation: Strictly Safe Final Blocking Design

## Configuration
1. **Existing Token Pair + Address Blocker**:
   - Matches token pairs within the same country.
   - Address post-filter: permissive numeric overlap OR Jaccard 3-gram similarity $> 0.15$ (or missing address).
2. **Targeted Address Recovery Blocker**:
   - Country + address numeric token with $\ge 4$ digits.
   - Document frequency $\le 5,000$ across S2 and S3.
3. **Candidate Deduplication**:
   - Candidate pairs deduplicated across blockers.
4. **Execution Architecture**:
   - Streaming sequential processing of S2 and S3.
   - Peak RAM controlled under 500 MB; zero temporary disk files created.

---

## Validation Results (10,000 S1 Entities)

| Metric | 10k Validation Value |
|---|---|
| **Number of S1 Entities Evaluated** | **10,000** |
| **Total True-Match Pairs** | **34,571** (S2: 16,653, S3: 17,918) |
| **Overall Candidate Recall** | **80.57%** (27,854 / 34,571) |
| **S2 Candidate Recall** | **79.60%** (13,256 / 16,653) |
| **S3 Candidate Recall** | **81.47%** (14,598 / 17,918) |
| **True-Match Pairs Missed by Blocking** | **6,717** |
| **Average Candidates per S1** | **783.1** |
| **Median Candidates per S1** | **235** |
| **P90 Candidates per S1** | **1,950** |
| **P95 Candidates per S1** | **3,344** |
| **P99 Candidates per S1** | **7,517** |
| **Maximum Candidates for One S1** | **20,555** |
| **Total Candidate Pairs Generated** | **7,830,753** |
| **S1 Entities with 0 Candidates** | **177** (1.77%) |
| **Execution Runtime** | **1342.3s** (22.37 min) |
| **Peak RAM** | **377.9 MB** |
| **Remaining C: Disk Space** | **6.15 GB** |

---

## Comparison: 100-Row Smoke Test vs. 10,000-Row Validation

| Metric | 100-row Smoke Test | 10,000-row Validation | Delta / Stability |
|---|---|---|---|
| **Overall Recall** | 81.59% (288 / 353) | 80.57% (27,854 / 34,571) | -1.02% |
| **S2 Recall** | 81.03% | 79.60% | -1.43% |
| **S3 Recall** | 82.12% | 81.47% | -0.65% |
| **Average Candidates / S1** | 624.2 | 783.1 | +158.9 |
| **Median Candidates / S1** | 230 | 235 | +5 |
| **P95 Candidates / S1** | 2,360 | 3,344 | +984 |
| **Max Candidates / S1** | 4,400 | 20,555 | +16155 |
| **Total Candidates** | 62,419 | 7,830,753 | ~125.5x scaling (expected 100x) |
