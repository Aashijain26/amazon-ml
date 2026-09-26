# Targeted Address Recovery Blocker Report

**Sample**: Same deterministic 100 S1 entities (`i % 22000 == 0`)  
**Total True-Match (GT) Pairs**: 353 (174 in S2, 179 in S3)  
**Baseline Blocker**: Token Pair + Address (271 / 353 recalled, 76.77% recall, 36,042 candidates)  
**Prior Miss Analysis**: 81 true-match pairs missed by `UNION(TokenPair+Addr, TokenTriple)` (77.05% recall)

---

## 1. Document Frequency Pre-Estimation & Safety Check

Across the 100 S1 entities, there are 78 unique `(country, address_number)` keys with $\ge 3$ digits (60 in US, 18 in India), and 44 keys with $\ge 4$ digits.

| Strategy Key | Filter Criteria | Usable Keys | Est. Total Candidates | Est. Max / S1 | Est. P95 / S1 | Standalone Safety Status |
|---|---|---|---|---|---|---|
| **A_4digit_cap5000** | $\ge 4$ digits, freq $\le 5,000$ | 44 | 26,530 | 2,624 | 1,374 | **PASS** (<5,000 max, <100,000 tot) |
| **B_3digit_cap100** | $\ge 3$ digits, freq $\le 100$ | 7 | 300 | 97 | 26 | **PASS** |
| **B_3digit_cap500** | $\ge 3$ digits, freq $\le 500$ | 30 | 6,835 | 479 | 435 | **PASS** |
| **B_3digit_cap1000** | $\ge 3$ digits, freq $\le 1,000$ | 35 | 10,415 | 794 | 567 | **PASS** |
| **B_3digit_cap5000** | $\ge 3$ digits, freq $\le 5,000$ | 69 | 86,135 | 4,477 | 4,290 | **PASS** |

*Note: All 9 address numbers with frequency $>5,000$ in S2/S3 are 3-digit numbers (e.g. 204, 200, 106, 114, 124, 306, 127, 701). All numbers with $\ge 4$ digits naturally have document frequency $\le 2,624$.*

---

## 2. Standalone Address Recovery Blocker Performance

| Address Strategy | Overall Recall | S2 Recall | S3 Recall | Recovered of 81 Misses | Avg Cands | Median | P95 | Max | Total Cands | Runtime |
|---|---|---|---|---|---|---|---|---|---|---|
| **A_4digit_cap5000** | **33.43%** (118/353) | 32.76% | 34.08% | **17 / 81** (21.0%) | 265.0 | 0 | 1,372 | 2,621 | 26,500 | 129.4s |
| **B_3digit_cap100** | **5.95%** (21/353) | 7.47% | 4.47% | **6 / 81** (7.4%) | 3.0 | 0 | 26 | 97 | 300 | 129.4s |
| **B_3digit_cap500** | **24.36%** (86/353) | 24.71% | 24.02% | **12 / 81** (14.8%) | 68.3 | 0 | 434 | 479 | 6,826 | 129.4s |
| **B_3digit_cap1000** | **28.61%** (101/353) | 29.31% | 27.93% | **16 / 81** (19.8%) | 104.0 | 0 | 566 | 794 | 10,405 | 129.4s |
| **B_3digit_cap5000** | **52.41%** (185/353) | 52.30% | 52.51% | **39 / 81** (48.1%) | 859.8 | 291 | 4,290 | 4,476 | 85,979 | 129.4s |

---

## 3. Union with Token Pair + Address Blocker

Baseline Token Pair + Address alone: **76.77% recall** (271 / 353 recalled, 82 missed vs standalone, 81 missed vs Union with Triple, 36,042 candidates).

| Blocker Union Combination | Overall Recall | S2 Recall | S3 Recall | New Recovered | Recovered / 81 Misses | Avg Cands | Med | P95 | Max | Total Cands | Union Safety |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **UNION + B_3digit_cap100** | 78.47% (277/353) | 78.74% | 78.21% | +6 | 6 / 81 (7.4%) | 363.3 | 31 | 2,055 | 4,400 | 36,327 | **PASS** |
| **UNION + B_3digit_cap500** | 80.17% (283/353) | 79.31% | 81.01% | +12 | 12 / 81 (14.8%) | 427.8 | 78 | 2,232 | 4,400 | 42,783 | **PASS** |
| **UNION + B_3digit_cap1000** | 81.30% (287/353) | 80.46% | 82.12% | +16 | 16 / 81 (19.8%) | 463.5 | 123 | 2,232 | 4,400 | 46,351 | **PASS** |
| **UNION + A_4digit_cap5000** | **81.59%** (288/353) | 81.03% | 82.12% | **+17** | **17 / 81** (21.0%) | 624.2 | 230 | 2,360 | 4,400 | 62,419 | **PASS** (Best Strict Safe) |
| **UNION + B_3digit_cap5000** | **87.82%** (310/353) | 88.51% | 87.15% | **+39** | **39 / 81** (48.1%) | 1,218.1 | 735 | 4,485 | 5,146 | 121,809 | *Exceeds 100k union cap* |

---

## 4. Key Takeaways

1. **Address numbers are high-precision recovery signals**: Even without matching name tokens, matching a 4-digit address number in the same country recovers 17 previously unrecoverable GT pairs, pushing recall from 76.77% to **81.59%** with only 62,419 total candidates.
2. **Strictly Safe vs Maximum Recall**:
   - Under strict safety limits ($\le 5,000$ max/S1 and $\le 100,000$ total candidates in the union), **`A_4digit_cap5000`** is the top-performing blocker: **81.59% recall**, max 4,400 candidates, 62,419 total.
   - If allowing slight candidate expansion ($\sim 121\text{k}$ total candidates, max 5,146), **`B_3digit_cap5000`** recovers **almost half of all previously missed pairs (39 / 81 = 48.1%)**, driving recall to an unprecedented **87.82%** (310 / 353 true matches).
