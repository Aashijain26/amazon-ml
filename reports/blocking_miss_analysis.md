# Blocking Miss Analysis

**Total GT pairs**: 353
**Recalled by UNION(TokenPair+Addr, TokenTriple)**: 272
**Missed**: 81
**Blocking recall**: 0.7705

## Category Breakdown

| Category | Count | % of Missed |
|---|---|---|
| address_has_numeric_overlap | 63 | 77.8% |
| single_token_matched_name | 36 | 44.4% |
| only_one_meaningful_matched_token | 36 | 44.4% |
| very_different_names | 32 | 39.5% |
| tokenization_or_subset_issue | 27 | 33.3% |
| cross_script_transliteration | 24 | 29.6% |
| address_no_numeric_overlap | 15 | 18.5% |
| word_order_or_abbreviation | 14 | 17.3% |
| name_has_abbreviation | 9 | 11.1% |
| single_token_s1_name | 6 | 7.4% |
| only_one_meaningful_s1_token | 6 | 7.4% |
| one_address_missing | 3 | 3.7% |

## Non-Latin Scripts

- Missed pairs involving non-Latin: **24** (29.6%)

## Source Breakdown

- S2: 41
- S3: 40

## Country Breakdown

- India: 47
- US: 34

## Name Similarity Statistics (Missed Pairs)

| Stat | Value |
|---|---|
| Mean | 0.5073 |
| Median | 0.5882 |
| Min | 0.0690 |
| Max | 1.0000 |
| p10 | 0.0857 |
| p25 | 0.1224 |
| p75 | 0.8205 |
| p90 | 0.9286 |

## Address Similarity Statistics (Missed Pairs with Both Addresses)

| Stat | Value |
|---|---|
| N | 78 |
| Mean | 0.7542 |
| Median | 0.8217 |
| Min | 0.0938 |
| Max | 1.0000 |

## Example Missed Pairs

### S1-958355339 → S2-451011636
- **S1 Name**: Uribe Rogers
- **Matched Name**: uriberogers.com
- **S1 Addr**: 426 Dunmore Drive, VA, Newport News City
- **M Addr**: 426  DUNMORE DR, NEWPORT NEWS CITY, VA
- **Name Sim**: 0.8148
- **Categories**: word_order_or_abbreviation, address_has_numeric_overlap

### S1-958355339 → S2-303402212
- **S1 Name**: Uribe Rogers
- **Matched Name**: Uribe Roger
- **S1 Addr**: 426 Dunmore Drive, VA, Newport News City
- **M Addr**: 426  DUNMORE DRIVE, NEWPORT NEWS CITY, VA
- **Name Sim**: 0.9565
- **Categories**: tokenization_or_subset_issue, address_has_numeric_overlap

### S1-848396720 → S2-395870159
- **S1 Name**: Cornerstone Cargo Dynamics
- **Matched Name**: Ariaha1o
- **S1 Addr**: 124 Brendan Woods Lane, Conroe, TX
- **M Addr**: 124 BRENDAN WOODS LANE, CONROE, TX
- **Name Sim**: 0.1765
- **Categories**: single_token_matched_name, only_one_meaningful_matched_token, very_different_names, address_has_numeric_overlap

### S1-540471876 → S2-828676578
- **S1 Name**: Jaipur Godavari Limited
- **Matched Name**: Jaipur Limited Partners
- **S1 Addr**: A-623, Govind Marg Malviya Nagar, Jaipur, Rajasthan
- **M Addr**: A-623 , GOVIND MARG MALVIAY NAGAR, JAIPUR, Rajasthan
- **Name Sim**: 0.6087
- **Categories**: tokenization_or_subset_issue, address_has_numeric_overlap

### S1-540471876 → S3-650698223
- **S1 Name**: Jaipur Godavari Limited
- **Matched Name**: Jaipur Gódavari
- **S1 Addr**: A-623, Govind Marg Malviya Nagar, Jaipur, Rajasthan
- **M Addr**: A-623, Govind Marg Malviya Nagar, Jaipur, RJ
- **Name Sim**: 0.7368
- **Categories**: tokenization_or_subset_issue, address_has_numeric_overlap

### S1-517391128 → S3-896698700
- **S1 Name**: Purvanchal & Sons Limited
- **Matched Name**: Shri Purvanchal & Sobns Limited (ID: 21906)
- **S1 Addr**: C/O Mr. Giridhari Rathod Post Karkheda Ward No 1 Tq Manora Karkheda District, Washim, Maharashtra
- **M Addr**: C/o Mr. Giridhari Rathod Post Karkheda Ward No 1 Tq Manora Karkheda District, Washim, MH
- **Name Sim**: 0.7353
- **Categories**: tokenization_or_subset_issue, address_has_numeric_overlap

### S1-217755441 → S2-17078971
- **S1 Name**: Family Center LLC
- **Matched Name**: #familycenter
- **S1 Addr**: 3000 Cotton Field Court, Azle, TX
- **M Addr**: TX, AZLE, 3000 Cotton Field Court
- **Name Sim**: 0.8
- **Categories**: single_token_matched_name, only_one_meaningful_matched_token, word_order_or_abbreviation, address_has_numeric_overlap

### S1-217755441 → S3-766002240
- **S1 Name**: Family Center LLC
- **Matched Name**: LLC Fami1y Cedrte
- **S1 Addr**: 3000 Cotton Field Court, Azle, TX
- **M Addr**: Cotton Field Court, Azle, Texas
- **Name Sim**: 0.5882
- **Categories**: word_order_or_abbreviation, address_no_numeric_overlap

### S1-955082803 → S3-875156795
- **S1 Name**: Wilson & Stewart, Inc
- **Matched Name**: Wilson & Stewatrat, Inc #73927
- **S1 Addr**: Pleasureville, 1032 Main Street, KY
- **M Addr**: Kentucky, 1032 Main St, Pleasureville
- **Name Sim**: 0.8235
- **Categories**: tokenization_or_subset_issue, address_has_numeric_overlap

### S1-118657256 → S2-316796252
- **S1 Name**: Shakti Management Pvt Ltd
- **Matched Name**: சக்தி மேனேஜ்மெண்ட் பிரைவேட் லிமிடெட்
- **S1 Addr**: No.2A, 2Nd Floor, 57, Ramani'S Kalpatharu, Coimbatore South, Coimbatore, Tamil Nadu
- **M Addr**: NO.2A, COIMBATORE SOUTH, COIMBATORE, Tamil Nadu
- **Name Sim**: 0.0984
- **Categories**: cross_script_transliteration, single_token_matched_name, only_one_meaningful_matched_token, very_different_names, address_no_numeric_overlap

### S1-118657256 → S2-697403493
- **S1 Name**: Shakti Management Pvt Ltd
- **Matched Name**: சக்தி மேனேஜ்மெண்ட் பிரைவேட் லிமிடெட்
- **S1 Addr**: No.2A, 2Nd Floor, 57, Ramani'S Kalpatharu, Coimbatore South, Coimbatore, Tamil Nadu
- **M Addr**: தமிழ்நாடு, #2A, COIMBATORE, 2ND FLOOR, 57, RAMANI'S KALPATHARU, COIMBATORE SOUTH
- **Name Sim**: 0.0984
- **Categories**: cross_script_transliteration, single_token_matched_name, only_one_meaningful_matched_token, very_different_names, address_has_numeric_overlap

### S1-118657256 → S3-306292279
- **S1 Name**: Shakti Management Pvt Ltd
- **Matched Name**: சக்தி மேனேஜ்மெண்ட் பிரைவேட் லிமிடெட்
- **S1 Addr**: No.2A, 2Nd Floor, 57, Ramani'S Kalpatharu, Coimbatore South, Coimbatore, Tamil Nadu
- **M Addr**: No 2A, TN, Coimbatore South, Coimbatore
- **Name Sim**: 0.0984
- **Categories**: cross_script_transliteration, single_token_matched_name, only_one_meaningful_matched_token, very_different_names, address_no_numeric_overlap

### S1-118657256 → S3-15821486
- **S1 Name**: Shakti Management Pvt Ltd
- **Matched Name**: Gildyuma
- **S1 Addr**: No.2A, 2Nd Floor, 57, Ramani'S Kalpatharu, Coimbatore South, Coimbatore, Tamil Nadu
- **M Addr**: Coimbatore, Coimbatore South, No.2A, 2Nd Floor, 57, Ramani'S Kalpatharu, Tamil Nadu
- **Name Sim**: 0.1818
- **Categories**: single_token_matched_name, only_one_meaningful_matched_token, very_different_names, address_has_numeric_overlap

### S1-633203190 → S2-583882740
- **S1 Name**: Oaktree & Brothers Ltd
- **Matched Name**: oaktreebrothers.com
- **S1 Addr**: 246, E, Egale Five Shrikrishna Colony, Patolewadi, Kolhapur, Maharashtra
- **M Addr**: 246, E, EGALE FIVE SHRIKRISHNA COLONY, PATOLEWADI, KOLHAPUR, महाराष्ट्र
- **Name Sim**: 0.7317
- **Categories**: word_order_or_abbreviation, address_has_numeric_overlap

### S1-633203190 → S3-731046625
- **S1 Name**: Oaktree & Brothers Ltd
- **Matched Name**: Oaktree and Borofhers Ltd
- **S1 Addr**: 246, E, Egale Five Shrikrishna Colony, Patolewadi, Kolhapur, Maharashtra
- **M Addr**: 
- **Name Sim**: 0.8511
- **Categories**: tokenization_or_subset_issue, one_address_missing

### S1-633203190 → S3-623088663
- **S1 Name**: Oaktree & Brothers Ltd
- **Matched Name**: Oaktree & Brthres Ltd
- **S1 Addr**: 246, E, Egale Five Shrikrishna Colony, Patolewadi, Kolhapur, Maharashtra
- **M Addr**: 246, E, Egale Five Shrikrishna Colony, Patolewadi, Kolhapur, MH
- **Name Sim**: 0.9302
- **Categories**: tokenization_or_subset_issue, address_has_numeric_overlap

### S1-562891503 → S3-834148626
- **S1 Name**: Hampton Biopharma LLC
- **Matched Name**: Hampton 8iopharma Llc
- **S1 Addr**: 1201 Office Park Road, Bldg 16, West Des Moines, IA
- **M Addr**: 1201 Office Park Road, Bldg. 16, W. Des Moines, Iowa
- **Name Sim**: 0.9524
- **Categories**: tokenization_or_subset_issue, address_has_numeric_overlap

### S1-870689759 → S2-914062387
- **S1 Name**: Syracuse Education Federation
- **Matched Name**: syracuseeducationfederation.com
- **S1 Addr**: 151 Oak Street, Syracuse, NY
- **M Addr**: 151 OAK STREET, NY, SYRACUSE
- **Name Sim**: 0.9
- **Categories**: word_order_or_abbreviation, address_has_numeric_overlap

### S1-870689759 → S3-904196278
- **S1 Name**: Syracuse Education Federation
- **Matched Name**: Avixylo
- **S1 Addr**: 151 Oak Street, Syracuse, NY
- **M Addr**: 151- Oak Street, Syracuse, New York
- **Name Sim**: 0.1111
- **Categories**: single_token_matched_name, only_one_meaningful_matched_token, very_different_names, address_has_numeric_overlap

### S1-949638063 → S2-840135167
- **S1 Name**: Federal Assets LLC
- **Matched Name**: Federal Ássets
- **S1 Addr**: 14452 Long Avenue, Midlothian, IL
- **M Addr**: 14452  LONG AVE, MIDLOTHIAN, IL
- **Name Sim**: 0.8125
- **Categories**: tokenization_or_subset_issue, address_has_numeric_overlap

### S1-409302795 → S3-789088383
- **S1 Name**: Hartwig Diversified
- **Matched Name**: Hartwig Center
- **S1 Addr**: 40 Rubeon May Drive, DE, Felton
- **M Addr**: 40 Rubeno May Dr, Felton, Delaware
- **Name Sim**: 0.6061
- **Categories**: tokenization_or_subset_issue, address_has_numeric_overlap

### S1-734483174 → S2-284034501
- **S1 Name**: Rosier Desert Tinto
- **Matched Name**: rosierdeserttinto.com
- **S1 Addr**: 1550 Rhine River Road, Uniontown, OH
- **M Addr**: 01550 RHINE RIVER ROAD, LAKE TWP, OH
- **Name Sim**: 0.85
- **Categories**: word_order_or_abbreviation, address_no_numeric_overlap

### S1-927170359 → S2-66204749
- **S1 Name**: Big Trading Pvt Ltd
- **Matched Name**: बिग ट्रेडिंग प्रा. लि.
- **S1 Addr**: Shop No-1 Jai Bharat Enclave Kakrolla More Main Najafgarh Road Uttam Nagar, New Delhi, West Delhi, Delhi
- **M Addr**: SHOP NO-##1 JAI BHARAT ENCLAVE KAKROLLA MORE MAIN NAJAFGARH ROAD UTTAM NAGAR, WEST DELHI, NEW DELHI, Delhi
- **Name Sim**: 0.1463
- **Categories**: cross_script_transliteration, single_token_matched_name, only_one_meaningful_matched_token, very_different_names, address_has_numeric_overlap

### S1-927170359 → S3-47513589
- **S1 Name**: Big Trading Pvt Ltd
- **Matched Name**: बिग ट्रेडिंग प्रा. लि.
- **S1 Addr**: Shop No-1 Jai Bharat Enclave Kakrolla More Main Najafgarh Road Uttam Nagar, New Delhi, West Delhi, Delhi
- **M Addr**: #2-04 Shop No-1 Jai Bharat Enclave Kakrolla More Main Najafgarh Road Uttam Nagar, New Delhi, West Delhi, DL
- **Name Sim**: 0.1463
- **Categories**: cross_script_transliteration, single_token_matched_name, only_one_meaningful_matched_token, very_different_names, address_has_numeric_overlap

### S1-363244812 → S2-810702011
- **S1 Name**: One Technology
- **Matched Name**: वन टेक्नोलॉजी
- **S1 Addr**: 306, Mumbai, Maharashtra, Mumbai City, Suparshav, S P Nagar, Mulund West
- **M Addr**: 306, SUPARSHAV, S P NAGAR, MULUND WEST, MUMBAI, MUMBAI CITY, Maharashtra
- **Name Sim**: 0.0741
- **Categories**: cross_script_transliteration, single_token_matched_name, only_one_meaningful_matched_token, very_different_names, name_has_abbreviation, address_has_numeric_overlap

### S1-363244812 → S3-103030603
- **S1 Name**: One Technology
- **Matched Name**: वन टेक्नोलॉजी
- **S1 Addr**: 306, Mumbai, Maharashtra, Mumbai City, Suparshav, S P Nagar, Mulund West
- **M Addr**: 306, Mumbai Ii, Mumbai City, महाराष्ट्र
- **Name Sim**: 0.0741
- **Categories**: cross_script_transliteration, single_token_matched_name, only_one_meaningful_matched_token, very_different_names, name_has_abbreviation, address_has_numeric_overlap

### S1-363244812 → S3-350610055
- **S1 Name**: One Technology
- **Matched Name**: वन टेक्नोलॉजी
- **S1 Addr**: 306, Mumbai, Maharashtra, Mumbai City, Suparshav, S P Nagar, Mulund West
- **M Addr**: 306, Suparshav, S P Nagar, Mulund West, Mumbai Ii, Mumbai City, MH
- **Name Sim**: 0.0741
- **Categories**: cross_script_transliteration, single_token_matched_name, only_one_meaningful_matched_token, very_different_names, name_has_abbreviation, address_has_numeric_overlap

### S1-363244812 → S3-751065638
- **S1 Name**: One Technology
- **Matched Name**: वन टेक्नोलॉजी
- **S1 Addr**: 306, Mumbai, Maharashtra, Mumbai City, Suparshav, S P Nagar, Mulund West
- **M Addr**: 306, Suparshav, S P Nagar, Mulund West, Mumbai Ii, Mumbai City, MH
- **Name Sim**: 0.0741
- **Categories**: cross_script_transliteration, single_token_matched_name, only_one_meaningful_matched_token, very_different_names, name_has_abbreviation, address_has_numeric_overlap

### S1-76009843 → S2-625660764
- **S1 Name**: RGI Health Ltd
- **Matched Name**: RGI Héalth Ltd
- **S1 Addr**: 701, Taboot Street Camp, Pune, Maharashtra
- **M Addr**: 701, TABOOT STREET CAMP, PUNE, Maharashtra
- **Name Sim**: 0.9286
- **Categories**: tokenization_or_subset_issue, address_has_numeric_overlap

### S1-76009843 → S3-813052981
- **S1 Name**: RGI Health Ltd
- **Matched Name**: rgihealth.com
- **S1 Addr**: 701, Taboot Street Camp, Pune, Maharashtra
- **M Addr**: 701, Taboot Street Camp, Poona, Mumbai, महाराष्ट्र
- **Name Sim**: 0.6667
- **Categories**: word_order_or_abbreviation, address_has_numeric_overlap

## Potential Recovery Blockers

1. **Single/few-token S1 names** (6 pairs): Use Country + single meaningful token with a strict frequency cap.
2. **Cross-script/transliteration** (24 pairs): Use Country + address numeric tokens for entities where name scripts differ.
3. **Address numeric overlap** (63 pairs): Use Country + shared address numerics (restricted scope).
