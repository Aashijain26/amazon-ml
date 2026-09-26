# Amazon ML Challenge 2026 - Data Profile Report

_Generated: 2026-09-26 00:01:30 — DuckDB streaming scan, no full RAM load_

---

## 1. File Inventory

| File | Filename | Size (MB) | Exists | Columns |
|---|---|---|---|---|
| train_source1 | train_source1.tsv | 200.34 | YES | 4 |
| train_source2 | train_source2.tsv | 466.63 | YES | 4 |
| train_source3 | train_source3.tsv | 480.37 | YES | 4 |
| train_ground_truth | train_ground_truth.tsv | 121.13 | YES | 2 |
| test_source1 | test_source1.tsv | 166.91 | YES | 4 |
| test_source2 | test_source2.tsv | 485.86 | YES | 4 |
| test_source3 | test_source3.tsv | 482.56 | YES | 4 |

---

## 2. Directory Structure

```
amazon ml challenge/
├── dataset/
│   ├── train/
│   │   ├── train_source1.tsv        (200.34 MB)
│   │   ├── train_source2.tsv        (466.63 MB)
│   │   ├── train_source3.tsv        (480.37 MB)
│   │   └── train_ground_truth.tsv   (121.13 MB)
│   └── test/
│       ├── test_source1.tsv         (166.91 MB)
│       ├── test_source2.tsv         (485.86 MB)
│       └── test_source3.tsv         (482.56 MB)
└── reports/
    ├── data_profile.md
    └── data_profile.json
```

---

## 3. Schema and Column Names

All seven source files share **exactly the same 4-column schema**:

| # | Column | Notes |
|---|---|---|
| 1 | `entity_id` | Unique ID — prefix indicates source (S1-, S2-, S3-) |
| 2 | `business_name` | Business name — English, Hindi (Devanagari), Kannada, French |
| 3 | `business_address` | Free-form address — varies by country conventions |
| 4 | `country` | Only `US`, `India`, `France` observed |

Ground truth columns:

| # | Column | Notes |
|---|---|---|
| 1 | `source1_entity_id` | References a Source 1 entity_id |
| 2 | `matched_entity_ids` | Comma-separated list of matching S2/S3 entity_ids |

---

## 4. Row Counts and File Sizes

| File | Size (MB) | Row Count |
|---|---|---|
| train_source1 | 200.34 | 2,206,821 |
| train_source2 | 466.63 | 5,034,616 |
| train_source3 | 480.37 | 5,285,603 |
| test_source1 | 166.91 | 1,732,544 |
| test_source2 | 485.86 | 4,887,273 |
| test_source3 | 482.56 | 5,082,316 |
| train_ground_truth | 121.13 | 2,206,821 |
| **TOTAL** | **~2,403 MB** | **26,435,994** |

> Source 2 and Source 3 are each ~2.3x larger than Source 1 — each S1 entity matches ~2-3 records per target source.

---

## 5. Entity ID Uniqueness

| File | Total | Unique | Duplicates | Unique? |
|---|---|---|---|---|
| train_source1 | 2,206,821 | 2,206,821 | 0 | YES |
| train_source2 | 5,034,616 | 5,034,616 | 0 | YES |
| train_source3 | 5,285,603 | 5,285,603 | 0 | YES |
| test_source1 | 1,732,544 | 1,732,544 | 0 | YES |
| test_source2 | 4,887,273 | 4,887,273 | 0 | YES |
| test_source3 | 5,082,316 | 5,082,316 | 0 | YES |

> **All entity IDs are globally unique within their source.** No deduplication needed before matching.

---

## 6. Country Distribution

### Training Data

| Country | Source 1 | Source 2 | Source 3 |
|---|---|---|---|
| India | 883,188 | 2,017,799 | 2,115,547 |
| US | 1,323,633 | 3,016,817 | 3,170,056 |

### Test Data

| Country | Source 1 | Source 2 | Source 3 |
|---|---|---|---|
| France | 259,452 | 703,378 | 731,615 |
| India | 809,986 | 2,312,565 | 2,405,000 |
| US | 663,106 | 1,871,330 | 1,945,701 |

> **CRITICAL:** Training contains only US + India. Test introduces **France (~15%)**. The model must generalise to French records with zero labelled training examples from France.

---

## 7. Missing Value Rates

| File | entity_id | business_name | business_address | country |
|---|---|---|---|---|
| train_source1 | 0.0% | 0.0% | 0.0% | 0.0% |
| train_source2 | 0.0% | 0.0% | 3.36% WARN | 0.0% |
| train_source3 | 0.0% | 0.0% | 3.33% WARN | 0.0% |
| test_source1 | 0.0% | 0.0% | 0.0% | 0.0% |
| test_source2 | 0.0% | 0.0% | 2.65% WARN | 0.0% |
| test_source3 | 0.0% | 0.0% | 2.68% WARN | 0.0% |

> `business_name` is 100% populated across all files. `business_address` is missing ~3% in Source 2 and Source 3. Name is the primary matching anchor.

---

## 8. Ground Truth Analysis

- **Columns:** `source1_entity_id`, `matched_entity_ids`
- **Format:** comma-separated, mixing S2-* and S3-* IDs
- **Total Source 1 entities:** 2,206,821
- **Entities with 0 matches:** 123,247 (5.58%)
- **Entities with 1 match:** 119,157 (5.40%)
- **Entities with 2+ matches:** 1,964,417 (89.02%)

### Match Count Distribution

| # Matches | # S1 Entities | % |
|---|---|---|
| 0 | 123,247 | 5.58% |
| 1 | 119,157 | 5.40% |
| 2 | 375,212 | 17.00% |
| 3 | 530,841 | 24.05% |
| 4 | 484,115 | 21.94% |
| 5 | 321,957 | 14.59% |
| 6 | 164,868 | 7.47% |
| 7 | 63,968 | 2.90% |
| 8 | 18,680 | 0.85% |
| 9 | 4,205 | 0.19% |
| 10 | 534 | 0.02% |
| 10+ | 37 | 0.00% |

> Modal match count is **3**. 89% of S1 entities have 2 or more matches across S2 and S3 combined.

---

## 9. Sample Records

### `train_source1` — first 5 rows

| entity_id | business_name | business_address | country |
| --- | --- | --- | --- |
| S1-925783039 | Orelee's Barbershop | 1795 Westchester Drive, High Point, NC | US |
| S1-773889195 | Prime Money | 17560 Ellis Road, Tahlequah, OK | US |
| S1-377745466 | B+ Retail Inc | 1712 Montebello Avenue, Phoenix, AZ | US |
| S1-133037285 | Christ Chapel | 2100 Cameron Drive, Unit APARTMENT G, Dundalk, MD | US |
| S1-755362802 | Prabhav Business Center | 797, Lake Town Block A, Kolkata, Howrah, West Bengal | India |

### `train_source2` — first 5 rows

| entity_id | business_name | business_address | country |
| --- | --- | --- | --- |
| S2-166376419 | राम मार्केटिंग प्राइवेट लिमिटेड | KH NO. -570/13, NEW DELHI, WEST DELHI, Delhi | India |
| S2-764573417 | -- Holloway Peak Inc Seafood | 105 ELM ST, MORGANTON, NC | US |
| S2-639257739 | आदित्य प्रॉपर्टीज एलएलपी | G-3/571, GULMOHAR COLONY, BHOPAL, Madhya Pradesh | India |
| S2-163963287 | Summit Inc | GREENSBORO, NC, 19 1/2 STARDUST TRAIL | US |
| S2-49942811 | Delta Tetlecommunication Inc | 914 PIERPONT AVE, CLEVELAND, OH | US |

### `train_source3` — first 5 rows

| entity_id | business_name | business_address | country |
| --- | --- | --- | --- |
| S3-202863386 | wilfordhancock.com | Mack Rd, Haltom City, Texas | US |
| S3-859268022 | International South Consultants Private Ltd |  | India |
| S3-22467283 | LLC Moncada Léarning Center | 5780 Fawn Ct, Fort Worth, Texas | US |
| S3-671162755 | Moyna's Coffee | 1 Ivanhoe Ave, PO Box 6009, Cincinnati, Ohio | US |
| S3-960981775 | Pvt. EFS Print Ventures Ltd. | Door No 183, 41St Cross, 22Nd Main 9Th Block Jayanagar, Bengaluru Urba | India |

### `train_ground_truth` — first 5 rows

| source1_entity_id | matched_entity_ids |
| --- | --- |
| S1-965667 | S2-681193310,S2-743505751,S3-775321672,S3-11291185,S3-860443364 |
| S1-55344266 | S2-249013014,S2-197070651,S3-478195123,S3-384364074 |
| S1-343815751 | S2-790675320,S2-479876582,S3-878454467 |
| S1-656753428 | S2-153058913,S2-24659151,S3-679606215 |
| S1-102811957 | S2-478959098,S2-553508714,S2-625774905,S3-728090388,S3-928796641,S3-44 |

### `test_source1` — first 5 rows

| entity_id | business_name | business_address | country |
| --- | --- | --- | --- |
| S1-714132312 | Zephay Labs Inc | 2621 Cotten Road, Tyler, TX | US |
| S1-106407869 | Vision Partners Corp | IA, Iowa City, 1064 Newton Rd, Unit 11 | US |
| S1-156285671 | << Team Ecole | 175 Boulevard du Président Franklin Roosevelt, Bordeaux, Nouvelle-Aqui | France |
| S1-689823050 | Red Perfect Trading | Mirzapur, Ews 12, Uttar Pradesh, Mirzapursadar, Awas Vikas Colony | India |
| S1-921369899 | ZNB Club SARL | Nouvelle-Aquitaine, La Teste-de-Buch, 5 bis Rue Pierre Dignac | France |

### `test_source2` — first 5 rows

| entity_id | business_name | business_address | country |
| --- | --- | --- | --- |
| S2-192345572 | Brahma Infosoft | COIMATORE COLONY, HUNSUR TQMYSORE DIST., Karnataka | India |
| S2-566025912 | Marina Ecole France Sarl | 63 R. DE DIEPPE, LILLE, Hauts-de-France | France |
| S2-158121477 | SCI Ptit Àmicale | 18 RUE JEN ZAY, Dunkerque, Nord | France |
| S2-89663826 | Apex Summit | 67 KENTUCKY ST, SALYERSVILLE, KY | US |
| S2-884102769 | Fresh Truist | 8264 FILLY COURT, ROANOKE COUNTY, VA | US |

### `test_source3` — first 5 rows

| entity_id | business_name | business_address | country |
| --- | --- | --- | --- |
| S3-462677478 | मॉडर्न फाइनेंस | No 10 Enkay Square, 448A, Udyog Vihar Phase V, Gurugram, Gurgaon, HR | India |
| S3-374810425 | Shri Sai Infratech Co | 3/115, East Delhi, DL | India |
| S3-198586129 | Fractales Amis Groupe S.A.S | 23 Rue Icmre, La Teste-de-buch, Gironde | France |
| S3-10300249 | Shri Supreme Consulting Private  (Limited) | H.no 910 A 3503, Mumbai, महाराष्ट्र | India |
| S3-604980231 | Prime Realty Ventures Public Limited | G.t. Karnal Road, Industrial Area, New Delhi, null, A-68, दिल्ली | India |

---

## 10. Key Findings and Strategy Implications

### Summary Table

| Finding | Detail |
|---|---|
| Schema | All 7 sources: 4 cols — entity_id, business_name, business_address, country |
| Scale | ~24.4M total records; S1 is the query set (~2.2M train / 1.7M test) |
| ID uniqueness | All entity IDs globally unique within source — no pre-dedup needed |
| Countries | Train: US + India. Test adds France (~15%) — zero-shot generalisation required |
| Missing data | business_name = 100% populated; business_address missing ~3% in S2/S3 |
| Script types | Hindi Devanagari, Kannada, French accents, English — multilingual matching |
| Match distribution | 89% of S1 entities have 2+ matches; modal = 3; max observed = 10+ |
| Address format | Highly inconsistent — field order, abbreviations, mixed casing |
| 0-match entities | 5.59% of S1 entities have NO match in ground truth |

### Strategic Recommendations

1. **Country-partition first** — Block S2/S3 candidates by country. ~60% reduction in candidate space immediately.

2. **Business name is the primary signal** — 100% non-null; use as the main blocking and scoring key.

3. **Multilingual normalisation is essential** — Transliterate Hindi/Kannada to Latin script; normalise French accents; lowercase all text; strip legal suffixes (Inc, Ltd, Pvt, Sarl, SAS, LLP, etc.).

4. **Address as secondary/disambiguation signal** — Extract city, state, pin/postal tokens for re-ranking when address is available.

5. **Blocking is mandatory** — 2.2M x 5M = ~11 trillion naive pairs; inverted n-gram index gives top-K candidates per S1 entity efficiently.

6. **France zero-shot** — Use language-agnostic features (token overlap, char n-gram Jaccard, normalised edit distance) since no French training labels exist.

7. **Multi-match output** — Return a *set* of matches per S1 entity, not top-1; tune similarity threshold carefully.

8. **0-match handling** — Model must output an empty match set for 5.59% of entities. Do not force a match.

9. **Asymmetric indexing** — Build inverted index on S2+S3 (larger); query with S1 (smaller).

10. **Recommended pipeline:**
```
S1 entity
  → country filter on S2 + S3
  → normalise/transliterate name + address
  → inverted n-gram name index → top-K candidates
  → pairwise feature scoring (name Jaccard, edit distance, address overlap)
  → threshold or learned classifier
  → output: matching_results.tsv + candidate_pairs.tsv
```