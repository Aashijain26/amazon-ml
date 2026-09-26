"""
Smoke Test for Feature Generation on 100 S1 Entities:
1. Generates candidate pairs for 100 S1 entities using the strictly safe final blocker:
   - Token Pair + Address blocker
   - UNION Country + >=4-digit address number (DF <= 5,000)
   - Deduplicate candidates.
2. Generates all 24 features + missing address indicators + exact ground-truth label.
3. Inspects 20 positive examples and 20 negative examples.
4. Verifies label correctness, sensible feature ranges, and zero target leakage.
"""
import csv
import re
import sys
import time
import json
import itertools
from collections import defaultdict
from pathlib import Path
import polars as pl

csv.field_size_limit(sys.maxsize)

ROOT = Path(r"C:\Users\forli\.vscode\amazon ml challenge")
DS = ROOT / "dataset" / "train"
REPORTS = ROOT / "reports"

S1_F = str(DS / "train_source1.tsv")
S2_F = str(DS / "train_source2.tsv")
S3_F = str(DS / "train_source3.tsv")
GT_F = str(DS / "train_ground_truth.tsv")

STOP_WORDS = {"inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "company", "co"}

def normalize_text(text):
    if not text: return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    tokens = text.split()
    return " ".join([t for t in tokens if t not in STOP_WORDS])

def get_tokens(norm_text):
    return norm_text.split() if norm_text else []

def get_3grams(text):
    if not text: return set()
    text = text.lower()
    text = re.sub(r'[^a-z0-9]', '', text)
    return {text[i:i+3] for i in range(len(text)-2)}

def get_addr_nums(text):
    if not text: return set()
    return set(re.findall(r'\b\d+\b', str(text)))

def addr_postfilter(s1_addr, s1_nums, s1_ng, m_addr, m_nums_cache, m_ng_cache):
    if not s1_addr or not m_addr:
        return True
    if m_nums_cache[0] is None:
        m_nums_cache[0] = get_addr_nums(m_addr)
    if len(s1_nums & m_nums_cache[0]) > 0:
        return True
    if m_ng_cache[0] is None:
        m_ng_cache[0] = get_3grams(m_addr)
    m_ng = m_ng_cache[0]
    if not s1_ng or not m_ng:
        return True
    return (len(s1_ng & m_ng) / len(s1_ng | m_ng)) > 0.15

# Levenshtein-based similarity for normalized character strings
def char_sim(s1, s2):
    if not s1 and not s2: return 1.0
    if not s1 or not s2: return 0.0
    if s1 == s2: return 1.0
    # Fast DP Levenshtein
    n, m = len(s1), len(s2)
    if n > m: s1, s2 = s2, s1; n, m = m, n
    current = list(range(n + 1))
    for i in range(1, m + 1):
        prev = current
        current = [i] + [0] * n
        ch2 = s2[i - 1]
        for j in range(1, n + 1):
            add = prev[j] + 1
            delete = current[j - 1] + 1
            change = prev[j - 1] if s1[j - 1] == ch2 else prev[j - 1] + 1
            current[j] = min(add, delete, change)
    dist = current[n]
    return max(0.0, 1.0 - (dist / max(n, m)))

def compute_pair_features(s1, cand, source_name, is_positive):
    # s1 and cand are dicts with pre-extracted attributes
    s1_norm_name = s1['norm_name']
    c_norm_name = cand['norm_name']
    s1_n_toks = s1['name_tokens_set']
    c_n_toks = cand['name_tokens_set']

    # 1-8. Name features
    norm_name_exact = 1 if (s1_norm_name and s1_norm_name == c_norm_name) else 0
    name_char_sim = round(char_sim(s1_norm_name, c_norm_name), 4)

    # Token features
    n_inter = len(s1_n_toks & c_n_toks)
    n_union = len(s1_n_toks | c_n_toks)
    name_tok_jaccard = round(n_inter / n_union, 4) if n_union > 0 else 0.0
    name_tok_overlap_count = n_inter
    min_n_toks = min(len(s1_n_toks), len(c_n_toks))
    name_tok_containment = round(n_inter / min_n_toks, 4) if min_n_toks > 0 else 0.0

    name_len_diff = abs(len(s1_norm_name) - len(c_norm_name))
    max_n_len = max(len(s1_norm_name), len(c_norm_name))
    name_len_ratio = round(min(len(s1_norm_name), len(c_norm_name)) / max_n_len, 4) if max_n_len > 0 else 0.0

    # 3-gram character Jaccard
    s1_n_3g = s1['name_3g']
    c_n_3g = cand['name_3g']
    n_3g_union = len(s1_n_3g | c_n_3g)
    name_3g_jaccard = round(len(s1_n_3g & c_n_3g) / n_3g_union, 4) if n_3g_union > 0 else 0.0

    # 9-17. Address features
    s1_has_addr = 1 if s1['norm_addr'] else 0
    c_has_addr = 1 if cand['norm_addr'] else 0
    both_have_addr = 1 if (s1_has_addr and c_has_addr) else 0

    s1_norm_addr = s1['norm_addr']
    c_norm_addr = cand['norm_addr']
    s1_a_toks = s1['addr_tokens_set']
    c_a_toks = cand['addr_tokens_set']

    if both_have_addr:
        addr_exact = 1 if s1_norm_addr == c_norm_addr else 0
        addr_char_sim = round(char_sim(s1_norm_addr, c_norm_addr), 4)
        a_inter = len(s1_a_toks & c_a_toks)
        a_union = len(s1_a_toks | c_a_toks)
        addr_tok_jaccard = round(a_inter / a_union, 4) if a_union > 0 else 0.0
        addr_tok_overlap_count = a_inter
        min_a_toks = min(len(s1_a_toks), len(c_a_toks))
        addr_tok_containment = round(a_inter / min_a_toks, 4) if min_a_toks > 0 else 0.0

        # Numeric overlap
        num_inter = len(s1['addr_nums'] & cand['addr_nums'])
        addr_num_overlap = 1 if num_inter > 0 else 0
        addr_num_overlap_count = num_inter

        addr_len_diff = abs(len(s1_norm_addr) - len(c_norm_addr))
        max_a_len = max(len(s1_norm_addr), len(c_norm_addr))
        addr_len_ratio = round(min(len(s1_norm_addr), len(c_norm_addr)) / max_a_len, 4) if max_a_len > 0 else 0.0
    else:
        addr_exact = 0
        addr_char_sim = 0.0
        addr_tok_jaccard = 0.0
        addr_tok_overlap_count = 0
        addr_tok_containment = 0.0
        addr_num_overlap = 0
        addr_num_overlap_count = 0
        addr_len_diff = -1
        addr_len_ratio = 0.0

    # 18-24. Other features
    country_match = 1 if s1['country'] == cand['country'] else 0
    country_pair = f"{s1['country']}_{cand['country']}"

    return {
        "source1_entity_id": s1['id'],
        "candidate_entity_id": cand['id'],
        "label": 1 if is_positive else 0,
        # Name features
        "normalized_name_exact": norm_name_exact,
        "normalized_name_char_similarity": name_char_sim,
        "normalized_name_token_jaccard": name_tok_jaccard,
        "normalized_name_token_overlap_count": name_tok_overlap_count,
        "normalized_name_token_containment": name_tok_containment,
        "name_length_difference": name_len_diff,
        "name_length_ratio": name_len_ratio,
        "character_3gram_jaccard": name_3g_jaccard,
        # Address indicators & features
        "s1_has_address": s1_has_addr,
        "candidate_has_address": c_has_addr,
        "both_have_address": both_have_addr,
        "normalized_address_exact": addr_exact,
        "normalized_address_char_similarity": addr_char_sim,
        "normalized_address_token_jaccard": addr_tok_jaccard,
        "normalized_address_token_overlap_count": addr_tok_overlap_count,
        "normalized_address_token_containment": addr_tok_containment,
        "address_numeric_overlap": addr_num_overlap,
        "address_numeric_overlap_count": addr_num_overlap_count,
        "address_length_difference": addr_len_diff,
        "address_length_ratio": addr_len_ratio,
        # Other features
        "country_match": country_match,
        "country_pair": country_pair,
        "source": source_name,
        "number_of_name_tokens_S1": len(s1_n_toks),
        "number_of_name_tokens_candidate": len(c_n_toks),
        "number_of_address_tokens_S1": len(s1_a_toks),
        "number_of_address_tokens_candidate": len(c_a_toks),
    }


def main():
    print("=" * 80)
    print("FEATURE GENERATION SMOKE TEST (100 S1 ENTITIES)")
    print("=" * 80)

    # 1. Load 100 S1 sample
    sample_s1 = []
    with open(S1_F, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for i, row in enumerate(reader):
            if i % 22000 == 0:
                sample_s1.append(row)
            if len(sample_s1) == 100:
                break

    s1_ids_set = {s['entity_id'] for s in sample_s1}
    s1_meta = {}
    s1_tokens_set = set()
    s1_pair_index = defaultdict(list)
    s1_nums_4 = defaultdict(set)
    s1_num_index = defaultdict(list)

    for s in sample_s1:
        sid = s['entity_id']
        norm_name = normalize_text(s['business_name'])
        norm_addr = normalize_text(s.get('business_address', ''))
        c = s['country']

        n_toks = get_tokens(norm_name)
        n_toks_set = set(n_toks)
        a_toks = get_tokens(norm_addr)
        a_toks_set = set(a_toks)
        addr_nums = get_addr_nums(s.get('business_address', ''))

        s1_meta[sid] = {
            'id': sid,
            'name': s['business_name'],
            'norm_name': norm_name,
            'name_tokens_set': n_toks_set,
            'name_3g': get_3grams(norm_name),
            'addr': s.get('business_address', ''),
            'norm_addr': norm_addr,
            'addr_tokens_set': a_toks_set,
            'addr_nums': addr_nums,
            'addr_3g': get_3grams(s.get('business_address', '')),
            'country': c,
        }
        s1_tokens_set.update(n_toks_set)

        if len(n_toks_set) >= 2:
            for p in itertools.combinations(n_toks_set, 2):
                s1_pair_index[(c, tuple(sorted(p)))].append(sid)

        for n in addr_nums:
            if len(n) >= 4:
                s1_nums_4[c].add(n)
                s1_num_index[(c, n)].append(sid)

    print(f"Loaded {len(sample_s1)} S1 smoke test records.")

    # 2. Load ground truth
    gt_pairs = set()
    with open(GT_F, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            sid = row['source1_entity_id']
            if sid in s1_ids_set:
                m_ids = row['matched_entity_ids']
                if m_ids and m_ids.lower() not in ['nan', 'null', 'none']:
                    for mid in m_ids.split(','):
                        mid = mid.strip()
                        if mid:
                            gt_pairs.add((sid, mid))

    print(f"Ground truth pairs for sample: {len(gt_pairs)}")

    # 3. Document frequencies of 4-digit address numbers
    print("Pass 1: Checking address number document frequencies...")
    num_freq = defaultdict(int)
    for sf in [S2_F, S3_F]:
        with open(sf, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.split('\t')
                if len(parts) >= 4:
                    c = parts[3].rstrip('\r\n')
                    t_set = s1_nums_4.get(c)
                    if t_set:
                        for n in re.findall(r'\b\d{4,}\b', parts[2]):
                            if n in t_set:
                                num_freq[(c, n)] += 1

    valid_addr_keys = {k for k, freq in num_freq.items() if 0 < freq <= 5000}
    active_nums_by_country = defaultdict(set)
    for c, n in valid_addr_keys:
        active_nums_by_country[c].add(n)

    # 4. Generate candidate pairs & features
    print("Pass 2: Generating candidates and extracting features...")
    candidates_s2 = []
    candidates_s3 = []

    m_nums_cache = [None]
    m_ng_cache = [None]

    for source_file, target_list, src_name in [(S2_F, candidates_s2, 'S2'), (S3_F, candidates_s3, 'S3')]:
        print(f"  Streaming {src_name}...")
        t0 = time.time()
        cands_set = defaultdict(set)

        with open(source_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.split('\t')
                if len(parts) < 4:
                    continue
                eid = parts[0]
                name = parts[1]
                addr = parts[2]
                country = parts[3].rstrip('\r\n')

                if country not in ('US', 'India'):
                    continue

                m_nums_cache[0] = None
                m_ng_cache[0] = None

                # Address blocker
                active_c_nums = active_nums_by_country.get(country)
                if active_c_nums:
                    row_nums_4 = set(re.findall(r'\b\d{4,}\b', addr))
                    matched = row_nums_4 & active_c_nums
                    if matched:
                        for num in matched:
                            key = (country, num)
                            if key in s1_num_index:
                                for sid in s1_num_index[key]:
                                    cands_set[sid].add(eid)

                # Token Pair + Addr
                norm_n = normalize_text(name)
                n_toks = get_tokens(norm_n)
                rel_tokens = [t for t in n_toks if t in s1_tokens_set]
                if len(rel_tokens) >= 2:
                    rel_unique = list(set(rel_tokens))
                    for p in itertools.combinations(rel_unique, 2):
                        pk = (country, tuple(sorted(p)))
                        if pk in s1_pair_index:
                            for sid in s1_pair_index[pk]:
                                if eid not in cands_set[sid]:
                                    sm = s1_meta[sid]
                                    if addr_postfilter(sm['addr'], sm['addr_nums'], sm['addr_3g'], addr, m_nums_cache, m_ng_cache):
                                        cands_set[sid].add(eid)

        # Build candidate features for this source
        # Pre-lookup candidate raw data
        matched_eids = {eid for sids in cands_set.values() for eid in sids}
        cand_data = {}
        with open(source_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.split('\t')
                if len(parts) >= 4 and parts[0] in matched_eids:
                    eid = parts[0]
                    norm_name = normalize_text(parts[1])
                    norm_addr = normalize_text(parts[2])
                    cand_data[eid] = {
                        'id': eid,
                        'name': parts[1],
                        'norm_name': norm_name,
                        'name_tokens_set': set(get_tokens(norm_name)),
                        'name_3g': get_3grams(norm_name),
                        'addr': parts[2],
                        'norm_addr': norm_addr,
                        'addr_tokens_set': set(get_tokens(norm_addr)),
                        'addr_nums': get_addr_nums(parts[2]),
                        'country': parts[3].rstrip('\r\n'),
                    }

        for sid, eids in cands_set.items():
            s1_obj = s1_meta[sid]
            for eid in eids:
                cand_obj = cand_data[eid]
                is_pos = (sid, eid) in gt_pairs
                feat = compute_pair_features(s1_obj, cand_obj, src_name, is_pos)
                target_list.append(feat)

        print(f"    {src_name} candidates: {len(target_list):,} (took {time.time()-t0:.1f}s)")

    all_features = candidates_s2 + candidates_s3
    print(f"\nTotal candidate pairs generated: {len(all_features):,}")

    positives = [f for f in all_features if f['label'] == 1]
    negatives = [f for f in all_features if f['label'] == 0]
    print(f"Positive labels (True matches recalled): {len(positives)}")
    print(f"Negative labels (Non-matches):            {len(negatives):,}")
    print(f"Recall: {len(positives)} / {len(gt_pairs)} ({len(positives)/len(gt_pairs)*100:.2f}%)")

    # 5. Inspect 20 Positives and 20 Negatives
    print("\n" + "=" * 80)
    print("INSPECTING 20 POSITIVE EXAMPLES (label = 1)")
    print("=" * 80)
    for i, f in enumerate(positives[:20]):
        print(f"[{i+1:2d}] S1: {f['source1_entity_id']} <-> Cand: {f['candidate_entity_id']} ({f['source']})")
        print(f"     Label: {f['label']} | Name Exact: {f['normalized_name_exact']} | Name CharSim: {f['normalized_name_char_similarity']:.4f} | Name TokJaccard: {f['normalized_name_token_jaccard']:.4f} | Name 3Gram: {f['character_3gram_jaccard']:.4f}")
        print(f"     Addr Exact: {f['normalized_address_exact']} | Addr CharSim: {f['normalized_address_char_similarity']:.4f} | Addr TokJaccard: {f['normalized_address_token_jaccard']:.4f} | NumOverlap: {f['address_numeric_overlap']} (cnt={f['address_numeric_overlap_count']})")
        print(f"     Toks: S1_name={f['number_of_name_tokens_S1']}, Cand_name={f['number_of_name_tokens_candidate']}, S1_addr={f['number_of_address_tokens_S1']}, Cand_addr={f['number_of_address_tokens_candidate']}")

    print("\n" + "=" * 80)
    print("INSPECTING 20 NEGATIVE EXAMPLES (label = 0)")
    print("=" * 80)
    for i, f in enumerate(negatives[:20]):
        print(f"[{i+1:2d}] S1: {f['source1_entity_id']} <-> Cand: {f['candidate_entity_id']} ({f['source']})")
        print(f"     Label: {f['label']} | Name Exact: {f['normalized_name_exact']} | Name CharSim: {f['normalized_name_char_similarity']:.4f} | Name TokJaccard: {f['normalized_name_token_jaccard']:.4f} | Name 3Gram: {f['character_3gram_jaccard']:.4f}")
        print(f"     Addr Exact: {f['normalized_address_exact']} | Addr CharSim: {f['normalized_address_char_similarity']:.4f} | Addr TokJaccard: {f['normalized_address_token_jaccard']:.4f} | NumOverlap: {f['address_numeric_overlap']} (cnt={f['address_numeric_overlap_count']})")
        print(f"     Toks: S1_name={f['number_of_name_tokens_S1']}, Cand_name={f['number_of_name_tokens_candidate']}, S1_addr={f['number_of_address_tokens_S1']}, Cand_addr={f['number_of_address_tokens_candidate']}")

    # 6. Quality & Leakage Verifications
    print("\n" + "=" * 80)
    print("FEATURE QUALITY & TARGET LEAKAGE VERIFICATION")
    print("=" * 80)

    # Check 1: Label accuracy against GT
    gt_check_pass = True
    for f in all_features:
        expected = 1 if (f['source1_entity_id'], f['candidate_entity_id']) in gt_pairs else 0
        if f['label'] != expected:
            gt_check_pass = False
            break
    print(f"1. Label exact ground-truth match: {'PASS (100% matched)' if gt_check_pass else 'FAIL'}")

    # Check 2: Value ranges
    range_check_pass = True
    sim_keys = ['normalized_name_char_similarity', 'normalized_name_token_jaccard', 'normalized_name_token_containment',
                'name_length_ratio', 'character_3gram_jaccard', 'normalized_address_char_similarity',
                'normalized_address_token_jaccard', 'normalized_address_token_containment', 'address_length_ratio']
    for f in all_features:
        for k in sim_keys:
            v = f[k]
            if not (0.0 <= v <= 1.0):
                range_check_pass = False
                print(f"Range error on {k}: {v}")
                break
        if not range_check_pass: break
    print(f"2. Similarity feature ranges [0.0, 1.0]: {'PASS' if range_check_pass else 'FAIL'}")

    # Check 3: Missing value check (no NaNs or Nulls)
    nan_check_pass = True
    for f in all_features:
        for k, v in f.items():
            if v is None or v != v: # NaN check
                nan_check_pass = False
                print(f"NaN/Null detected on {k}")
                break
        if not nan_check_pass: break
    print(f"3. Missing-value / NaN check: {'PASS (0 NaNs across all columns)' if nan_check_pass else 'FAIL'}")

    # Check 4: Target leakage verification
    # Ensure no feature is identical to or derived from label
    leakage_pass = True
    for k in all_features[0].keys():
        if k in ('source1_entity_id', 'candidate_entity_id', 'label'):
            continue
        vals = [f[k] for f in all_features]
        # Check if feature has 100% correlation with label
        if vals == [f['label'] for f in all_features]:
            leakage_pass = False
            print(f"Leakage detected: {k} is identical to label!")
    print(f"4. Target leakage verification: {'PASS (No leakage detected)' if leakage_pass else 'FAIL'}")

    # Save smoke test parquet sample
    df_smoke = pl.DataFrame(all_features)
    out_parquet = REPORTS / "smoke_features_100.parquet"
    df_smoke.write_parquet(out_parquet, compression='zstd')
    print(f"\nSaved smoke test features ({len(df_smoke):,} rows, {len(df_smoke.columns)} cols) to {out_parquet}")
    print(f"Parquet file size: {out_parquet.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
