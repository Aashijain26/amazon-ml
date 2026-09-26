# Amazon ML Challenge 2026 – True Match Pattern Analysis

_Generated: 2026-09-26 00:29:22_
_Total GT pairs in DB: 7,638,365 | Joined pairs: 7,638,365 | Pairs analysed: 15,000_

---

## 1. Name Similarity Statistics

| Metric | Value |
|---|---|
| Sample pairs | 15,000 |
| Exact raw name match | 710 (4.73%) |
| Exact normalised name match | 3,283 (21.89%) |
| Token Jaccard — avg | 0.6118 |
| Token Jaccard — median | 0.6667 |
| Token Jaccard ≥ 0.50 | 76.17% |
| Token Jaccard ≥ 0.80 | 31.94% |
| Char sim (raw) avg/med | 0.6927 / 0.8058 |
| Char sim (normalised) avg/med | 0.7913 / 0.875 |
| Char sim (norm) ≥ 0.70 | 77.82% |
| Char sim (norm) ≥ 0.90 | 44.03% |
| Token F1 avg/med | 0.6934 / 0.8 |
| Token F1 ≥ 0.50 | 83.11% |
| Token F1 ≥ 0.80 | 50.7% |
| Avg name length difference (chars) | 3.8247 |

### Script Combinations (top 10)

| S1 Script | Matched Script | Count |
|---|---|---|
| latin_ascii | latin_ascii | 13,899 |
| latin_ascii | devanagari | 622 |
| latin_ascii | other_non_latin | 479 |

---

## 2. Address Similarity Statistics

| Metric | Value |
|---|---|
| Total pairs | 15,000 |
| Pairs with ANY address missing | 625 (4.17%) |
| Pairs with BOTH addresses present | 14,375 |
| Exact raw address match | 333 (2.32%) |
| Exact normalised address match | 1,254 (8.72%) |
| Address Jaccard avg/med | 0.6254 / 0.6364 |
| Address Jaccard ≥ 0.30 | 91.28% |
| Address Jaccard ≥ 0.50 | 70.41% |
| Address char sim avg/med | 0.5792 / 0.5263 |
| Number tokens agree | 10,604 (89.67% of pairs with numeric tokens) |
| Number tokens disagree | 1,221 |
| No numeric tokens to compare | 2,550 |

---

## 3. Country Agreement

| Metric | Value |
|---|---|
| Country matches | 15,000 (100.0%) |
| Country mismatches | 0 (0.0%) |

---

## 4. Multiple Match Analysis

### Match Count Distribution (full ground truth)

| # Matches | # S1 Entities |
|---|---|
| 1 | 119,157 |
| 2 | 375,212 |
| 3 | 530,841 |
| 4 | 484,115 |
| 5 | 321,957 |
| 6 | 164,868 |
| 7 | 63,968 |
| 8 | 18,680 |
| 9 | 4,205 |
| 10 | 534 |
| 11 | 37 |

- **Mean matches per S1:** 3.666
- **Avg S2 matches per multi-match S1:** 1.85
- **Avg S3 matches per multi-match S1:** 1.977
- **Intra-cluster name char sim avg/median:** 0.7217 / 0.7778
- **Intra-cluster sim ≥ 0.70:** 64.8%

> Multiple matches for a single S1 entity are **NOT identical copies** — they represent different representations of the same real-world business across sources.

---

## 5. Zero-Match Entity Inspection

| Metric | Value |
|---|---|
| Total zero-match S1 entities | 123,247 |
| Avg name length | 21.5882 chars |
| Names containing digits | 0.0% |
| Address missing | 0.0% |
| Country distribution | {'India': 10, 'US': 7} |

### Zero-Match Sample Records

| entity_id | name | address | country |
|---|---|---|---|
| S1-85293630 | Vee Sangh Corporation | C 3 3Rd Floor Sunshine, Apartmentnearodean Cinema, | India |
| S1-188537870 | Lamb, Eleonora, DDS | 2401 Southern Avenue, Unit 35, Tempe, AZ | US |
| S1-994539633 | F/J Technology, Inc. | Unit APT C, IN, Evansville, 734 Harpy Street | US |
| S1-167374659 | BLR Consultancy Private Limited | 16 Starnd Road, 2Nd Floor, Diamond Heritage, 202D, | India |
| S1-685668511 | Golden Tavern | 7 Turtle Crossing Lane, Rosendale, NY | US |
| S1-472956926 | Allen, Gunderson & Loudermilk | AL, Horton, 1375 Holland Road | US |
| S1-373925251 | Apex Management Pvt Ltd | No. 227, Akarsh Plaza, 1St Stage, 5Th Phase Sivana | India |
| S1-597792878 | Ross, Agata, DO | 256 Caswell Drive, Gahanna, OH | US |
| S1-546029195 | Services Dee Craft Private Limited | C/O Sajendra Kumar Sinha, 858Professor Colony Nort | India |
| S1-989178753 | Rapid Rocky Auto Inc | 4667 503, KY, Little Sandy | US |
| S1-464558465 | Bombay Energy LLP | S No 192-198, Bachupally, Qutubullapur, Hyderabad, | India |
| S1-730968394 | New Exports Private Limited | 228-6, Jai Yogeshwar Society M G School Road, Igat | India |

---

## 6. False-Candidate Analysis (Name Separability)

| Metric | True Matches | False Candidates (same first token, same country) |
|---|---|---|
| Char sim avg | 0.7944 | 0.5419 |
| Char sim median | 0.875 | 0.5333 |
| Char sim ≥ 0.70 | 78.2% | 12.05% |
| Char sim ≥ 0.90 | 44.04% | 0.89% |
| **Gap (avg)** | **0.2525** | — |
| **Gap (median)** | **0.3417** | — |

_False candidates built: 9,076_

---

## 7. Name Difference Pattern Taxonomy

_(Heuristic counts on 15,000 sampled pairs)_

| Pattern | % of pairs |
|---|---|
| Token-subset (one name's tokens are subset of the other) | 25.47% |
| Same token set, different order | 5.78% |
| Differing tokens are legal suffixes only (Inc/Ltd/Pvt/Sarl…) | 61.17% |
| Has extra meaningful (non-legal) tokens | 40.65% |

---

## 8. Representative Examples

### Exact Normalised Name

| S1 Name | Matched Name | Src | Name Sim | Addr Jac |
|---|---|---|---|---|
| Harless College | Harless College | S3 | 1.000 | 0.286 |
| ZS Atlanticus LLC | ZS Atlanticus Llc | S2 | 1.000 | 0.667 |
| Jenkins Entertainment | jenkins entertainment | S3 | 1.000 | 0.600 |
| Felicdad's Pinnacle Tax Service | FELICDAD'S PINNACLE TAX SERVICE | S2 | 1.000 | 0.455 |
| Carter, Osullivan & Buckley | Carter Osullivan & Buckley | S2 | 1.000 | 0.429 |
| Naque LLC | naque llc | S3 | 1.000 | 0.375 |
| Saint Chapel | Saint Chapel | S2 | 1.000 | 1.000 |
| Day Polestar of Louisville | Day Polestar Of Louisville | S3 | 1.000 | 0.714 |

### High Similarity (0.70–0.90)

| S1 Name | Matched Name | Src | Name Sim | Addr Jac |
|---|---|---|---|---|
| Wylie Reliable Pbc LLC | Wylie Rbilble Pbc LLC | S3 | 0.884 | 0.444 |
| Hester and Aldridge Nexus LLC | HESTER & ALDRIDGE NEXUS L.L.C. | S2 | 0.893 | 1.000 |
| Nano (india) Private Limited | Nano (india) Private | S2 | 0.818 | 0.706 |
| Family Blue Clinic Inc. | FAMILYBLUECLINIC.COM | S2 | 0.857 | 0.714 |
| Media Positive Ltd | Media Positive | S3 | 0.875 | 1.000 |
| Carmel Family Unified Chiropractic Inc | Carmel Family Unified | S2 | 0.712 | 0.625 |
| Innovative Elite Spectral | Innovative-Elite | S3 | 0.780 | 0.429 |
| Malkowski Avalanche of New Bern LLC | Malkowski Avalanche of Bern LLC Center | S2 | 0.849 | 0.857 |

### Medium Similarity (0.40–0.70)

| S1 Name | Matched Name | Src | Name Sim | Addr Jac |
|---|---|---|---|---|
| Asia Ventures (India) Limited | Limited Asia Ventures (Idom)s | S3 | 0.618 | 0.667 |
| Kelly & Boyd | Bóyd Kelly Partners | S3 | 0.414 | 0.667 |
| Jordan, Nagel & Swan LLC | Jordan, Nage1 & | S2 | 0.667 | 0.500 |
| Qubic & Co | & Co Qubic | S3 | 0.625 | 0.833 |
| Ross and Garner Inc | róssgarner.com | S3 | 0.667 | 0.250 |
| Ramonda T. Ruch, Ph.D., DDS PC | (PC) T. Rsél, Ph.D., DDS Ramonda | S3 | 0.538 | 0.429 |
| ULX Mercantile Private Limited | ulxmercantile.com | S2 | 0.638 | 1.000 |
| Rohini Exports Private Limited | Rohini  Exports | S3 | 0.636 | 0.333 |

### Low Similarity (< 0.40)

| S1 Name | Matched Name | Src | Name Sim | Addr Jac |
|---|---|---|---|---|
| Value Integrated Seas, LLC | Evofaye | S3 | 0.188 | 0.778 |
| Gold Estate Limited | गोल्ड एस्टेट लिमिटेड | S3 | 0.103 | 0.864 |
| Dynamic Products Private Limited | डायनामिक प्रोडक्ट्स प्राइवेट लिमिटेड | S3 | 0.088 | 0.533 |
| Engstrom Crystal Couriers | Fluxwex | S2 | 0.062 | 0.556 |
| Baba Healthcare Pvt Ltd | ବାବା ହେଲ୍ଥକେୟାର୍ ପ୍ରାଇଭେଟ୍ ଲିମିଟେଡ୍ | S2 | 0.111 | 0.778 |
| High Solutions Pvt Ltd | હાઇ સોલ્યુશન્સ પ્રા. લિ. | S2 | 0.143 | 0.692 |
| Saint Baptist Church | Cirahalozeta | S3 | 0.188 | 0.700 |
| Apex Tech Private Limited | एपेक्स टेक प्राइवेट लिमिटेड | S2 | 0.115 | 0.211 |

---

## 9. Conclusions

### A. What We KNOW from the Data (empirical facts, measured on ground truth)

1. **Exact normalised name match: 21.89%** of true pairs share the same normalised name.
2. **Normalised char sim median is 0.875** (avg 0.7913): the majority of true pairs have moderate-to-high name similarity, but the distribution is wide.
3. **77.82% of true pairs** have name char sim ≥ 0.70; only **44.03% ≥ 0.90** — a high threshold alone will miss many real matches.
4. **Address is missing in 4.17%** of true-match pairs (at least one side). Address cannot be the primary signal.
5. **Country matches in 100.0%** of true pairs — country is essentially a perfect partitioning/blocking key.
6. **Separation gap (true vs. false candidate name sim): avg = 0.2525, median = 0.3417** — true matches score meaningfully higher than same-first-token non-matches.
7. **Intra-cluster sim avg = 0.7217**, with only 64.8% ≥ 0.70 — multiple S2/S3 records matching one S1 entity are NOT near-identical; they are different representations.
8. **Legal suffix variation (61.17% of pairs)** and **word-order (5.78% of pairs)** are common name variation patterns.

### B. What Is Only a Hypothesis (not yet measured)

1. That transliteration of Hindi/Kannada names to Latin will significantly improve name similarity scores.
2. That address-based features will add meaningful recall beyond name-only matching.
3. That French entity matching (unseen in training) follows the same similarity distribution as US/India.
4. That a single global similarity threshold can distinguish true from false matches across all countries.

### C. Which Features Appear Most Promising

1. **Normalised character similarity on `business_name`** — strongest single separator between true and false matches.
2. **Token Jaccard on `business_name`** — complementary to char sim for token-subset and word-order variants.
3. **`country` field** — near-perfect agreement; use as a mandatory hard partition (not a soft feature).
4. **Legal suffix normalisation** — remove Inc/Ltd/Pvt/Sarl etc. before comparison; reduces noise in a measurable fraction of pairs.
5. **Address token overlap** — secondary signal when both addresses present; number-token agreement is particularly discriminative.

### D. Assumptions That Should NOT Be Made Yet

1. Do NOT assume a single similarity threshold works for US, India, and France equally.
2. Do NOT assume address features are reliable — 3%+ missing rate and extreme format variance.
3. Do NOT assume low-sim pairs (< 0.40) are always false — some genuine matches have very different text representations.
4. Do NOT assume intra-cluster records are near-identical duplicates — they are not.
5. Do NOT assume name char-sim alone is sufficient — the distribution overlap between true and false candidates is significant at lower thresholds.

### E. Recommended Next Experiment

**Blocking recall measurement (before candidate generation implementation):**

Design a trigram/BM25 blocking strategy on normalised `business_name`, then measure:
- Recall@K: what fraction of true-match pairs survive blocking at top-K candidates per S1 entity?
- Candidate set size: what K is needed to achieve ≥ 95% recall?
- Country-partition benefit: how much does country-filtering reduce candidate set before blocking?

This experiment will determine whether a simple trigram index is sufficient or whether we need phonetic/transliteration-aware blocking before building the full pipeline.

**Do NOT proceed to implementation until confirmed.**