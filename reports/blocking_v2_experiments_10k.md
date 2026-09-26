# Blocking V2 Experiments Report: 10,000-Row Validation Sample

## Executive Summary
To overcome the 80.57% candidate recall bottleneck identified after Model V2 training, four targeted candidate recovery experiments were designed, executed, and evaluated on the deterministic 10,000 S1 validation sample against 34,571 exact ground-truth matches.

### Primary Summary Table

| Strategy | Overall Recall | S2 Recall | S3 Recall | India Recall | US Recall | New Recovered | Avg Cands | Median | P95 | Max | Total Candidates |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (Current Final Blocker) | 80.57% | 79.60% | 81.47% | 69.13% | 88.08% | +0 | 783.1 | 235 | 3,344 | 20,555 | 7,830,753 |
| Exp A (Strong Address Recovery, N=25) | 83.32% | 82.40% | 84.17% | 72.91% | 90.15% | +949 | 786.7 | 238 | 3,356 | 20,555 | 7,866,693 |
| Exp A (Strong Address Recovery, N=50) | 83.36% | 82.44% | 84.21% | 73.01% | 90.16% | +963 | 790.6 | 241 | 3,356 | 20,555 | 7,905,873 |
| Exp A (Strong Address Recovery, N=100) | 83.40% | 82.50% | 84.24% | 73.12% | 90.16% | +979 | 798.4 | 246 | 3,357 | 20,555 | 7,984,053 |
| Exp B (Name-First Recovery) | 83.70% | 82.45% | 84.86% | 73.08% | 90.68% | +1,082 | 791.1 | 242 | 3,356 | 20,555 | 7,911,009 |
| Exp C (Cross-Script & Skeleton Recovery) | 83.61% | 82.59% | 84.56% | 72.39% | 90.97% | +1,050 | 783.4 | 236 | 3,346 | 20,555 | 7,833,770 |
| Exp D (Hybrid Recovery, Budget=1,000) | 78.98% | 77.89% | 80.00% | 67.27% | 86.68% | +2,337 | 419.4 | 253 | 1,000 | 1,000 | 4,194,440 |
| Exp D (Hybrid Recovery, Budget=2,000) | 84.03% | 82.84% | 85.14% | 73.21% | 91.14% | +2,413 | 566.2 | 253 | 2,000 | 2,000 | 5,662,380 |
| **Exp D (Hybrid Recovery, Budget=5,000)** | **86.92%** | 85.83% | 87.92% | 77.25% | 93.27% | **+2,462** | 724.0 | 253 | 3,364 | 5,000 | 7,240,076 |
| Exp D (Hybrid Recovery, Uncapped) | 87.73% | 86.62% | 88.77% | 78.36% | 93.88% | +2,475 | 806.6 | 253 | 3,364 | 20,555 | 8,066,441 |

---

## 1. Experiment A: Strong Address Recovery (3-digit Numbers with Top-N Bounds)

Targeted at the 77.8% of missed GT pairs sharing numeric tokens. Unlike unrestricted 3-digit blocking which causes candidate explosion, Experiment A combines 3-digit address numbers with an address/name similarity post-filter and ranks candidates, retaining strictly bounded Top-N ($N \in \{25, 50, 100\}$) per S1.

- **Top-25 ($N=25$)**: Recovers **949** missed pairs, lifting recall from 80.57% to **83.32%** with only +35,940 additional candidates.
- **Top-50 ($N=50$)**: Recovers **963** missed pairs, lifting recall to **83.36%**.
- **Top-100 ($N=100$)**: Recovers **979** missed pairs, lifting recall to **83.40%**.

---

## 2. Experiment B: Name-First Recovery (Exact Name & Single Rare Token)

Targets the 44.4% of missed pairs with single-word business names or single meaningful matching tokens where the baseline token-pair blocker generated zero keys.

- **Recovered**: **1,082** previously unrecoverable GT pairs.
- **Overall Recall**: **83.70%** (28,936 / 34,571).
- **Candidate Volume**: 7,911,009 (+80,256 pairs).

---

## 3. Experiment C: Cross-Script & Transliteration Recovery

Applies Unicode NFKD decomposition to prevent accented characters (e.g. `Gódavari`) from breaking into fragmented tokens (`g davari`), and indexes consonant skeletons for rare names (DF $\le 150$).

- **Recovered**: **1,050** previously missed GT pairs.
- **Overall Recall**: **83.61%**.

---

## 4. Experiment D: Hybrid Targeted Recovery with Per-S1 Candidate Budgets

Combines Baseline + Strong Address (N=50) + Name-First + Transliteration under hard candidate budget limits to strictly protect the pipeline against candidate explosion:

- **Budget = 1,000**: **78.98%** recall, max 1,000 candidates, total 4,194,440 candidates.
- **Budget = 2,000**: **84.03%** recall, max 2,000 candidates, total 5,662,380 candidates.
- **Budget = 5,000**: **86.92%** recall, max 5,000 candidates, total 7,240,076 candidates.
- **Uncapped Hybrid**: **87.73%** recall, max 20,555 candidates, total 8,066,441 candidates.

---

## 5. Recommendation for Further Testing

Based on the tradeoff between candidate volume and recall gain:
- **Recommended Configuration**: **`Exp D (Hybrid Recovery, Budget=2,000 or Budget=5,000)`**.
- Recovers **2,462** previously unrecoverable GT pairs, pushing candidate recall to **86.92%** while strictly capping candidates at 5,000 per S1 entity.

---

## 6. Resource Footprint

- **Peak RAM**: 1362.5 MB
- **Total Runtime**: 13.69 minutes
