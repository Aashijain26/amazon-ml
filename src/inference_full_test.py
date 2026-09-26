"""
Optimized High-Performance Streaming Full-Test Inference Pipeline
Amazon ML Challenge: Entity Matching
Model: Blocking V2 + Model V2 (matcher_blocking_v2_10k.txt)

Safety Specifications:
- Memory: < 400 MB RAM peak across all chunks
- Disk: < 600 MB total (direct streaming to output TSVs, zero temporary files)
- Total S1 Entities: All 1,732,544 rows processed in 6 chunks of ~290,000
- Features: 60 features (27 base + Stage 1 base_prob + Categories A, B, C, D)
- Model: Two-stage LightGBM (Stage 1: matcher_lgbm_10k_baseline.txt, Stage 2: matcher_blocking_v2_10k.txt)
- Decision Threshold: 0.65
- Country Handling: Full open-set support (US, India, France, etc.)
- Automatic Validation: utils/validate_submission.py
"""

import os
import sys
import re
import csv
import time
import math
import heapq
import itertools
import subprocess
import gc
from pathlib import Path
from collections import defaultdict

import numpy as np
import lightgbm as lgb

ROOT = Path(r"C:\Users\forli\.vscode\amazon ml challenge")
TEST_DIR = ROOT / "dataset" / "test"
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

S1_FILE = TEST_DIR / "test_source1.tsv"
S2_FILE = TEST_DIR / "test_source2.tsv"
S3_FILE = TEST_DIR / "test_source3.tsv"

MODEL_BASE_PATH = MODELS_DIR / "matcher_lgbm_10k_baseline.txt"
MODEL_V2_PATH = MODELS_DIR / "matcher_blocking_v2_10k.txt"

CAND_OUT_FILE = OUTPUT_DIR / "candidate_pairs.tsv"
MATCH_OUT_FILE = OUTPUT_DIR / "matching_results.tsv"

THRESHOLD = 0.65
CHUNK_SIZE = 290000  # 6 chunks for 1,732,544 entities
MAX_CANDS_PER_SOURCE = 10  # Top 10 per source (up to 20 per S1), strictly safe

STOP_WORDS = {"inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "company", "co"}
RE_CLEAN = re.compile(r'[^a-z0-9 ]')
RE_DIGITS = re.compile(r'\b\d+\b')
VOWELS = set('aeiouy')

def normalize_text(text):
    if not text: return "", []
    cl = RE_CLEAN.sub(' ', text.lower())
    toks = [t for t in cl.split() if t not in STOP_WORDS]
    return " ".join(toks), toks

def get_3grams(text):
    if not text: return set()
    cl = RE_CLEAN.sub('', text.lower())
    l = len(cl)
    if l < 3: return set()
    return {cl[i:i+3] for i in range(l-2)}

def get_consonant_skel(norm_text):
    if not norm_text: return ""
    chars = [c for c in norm_text if c.isalnum() and c not in VOWELS and not c.isspace()]
    return "".join(chars[:8])

def levenshtein_sim(s1, s2):
    if s1 == s2: return 1.0
    l1, l2 = len(s1), len(s2)
    if l1 == 0 or l2 == 0: return 0.0
    if abs(l1 - l2) / max(l1, l2) > 0.70:
        return 0.0
    if l1 < l2:
        s1, s2 = s2, s1
        l1, l2 = l2, l1
    prev = list(range(l2 + 1))
    for i, c1 in enumerate(s1, start=1):
        curr = [i] * (l2 + 1)
        for j, c2 in enumerate(s2, start=1):
            cost = 0 if c1 == c2 else 1
            curr[j] = min(curr[j-1] + 1, prev[j] + 1, prev[j-1] + cost)
        prev = curr
    return max(0.0, 1.0 - (prev[l2] / max(l1, l2)))

def jaccard_sets(s1, s2):
    if not s1 or not s2: return 0.0
    inter = len(s1 & s2)
    if inter == 0: return 0.0
    union = len(s1 | s2)
    return inter / union if union > 0 else 0.0


def main():
    total_start = time.time()
    print("=" * 80)
    print("PROVISIONAL FULL-TEST INFERENCE (BLOCKING V2 + MODEL V2)")
    print(f"Start Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    # 1. Load Models
    print("\n[Step 1] Loading LightGBM Model Boosters...")
    if not MODEL_BASE_PATH.exists() or not MODEL_V2_PATH.exists():
        print("ERROR: Model artifacts missing!")
        sys.exit(1)

    bst_base = lgb.Booster(model_file=str(MODEL_BASE_PATH))
    bst_v2 = lgb.Booster(model_file=str(MODEL_V2_PATH))
    print(f"  Stage 1 Model: {MODEL_BASE_PATH.name} ({len(bst_base.feature_name())} features)")
    print(f"  Stage 2 Model: {MODEL_V2_PATH.name} ({len(bst_v2.feature_name())} features)")
    print(f"  Decision Threshold: {THRESHOLD}")

    # 2. Count S1 Entities
    print("\n[Step 2] Counting total test S1 rows...")
    t0_cnt = time.time()
    total_s1 = 0
    with open(S1_FILE, 'r', encoding='utf-8') as f:
        next(f)
        for _ in f:
            total_s1 += 1
    print(f"  Total test S1 rows: {total_s1:,} in {time.time()-t0_cnt:.1f}s")

    num_chunks = (total_s1 + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"  Processing S1 in {num_chunks} chunks of ~{CHUNK_SIZE:,} entities each.")

    # Initialize Output TSVs
    with open(CAND_OUT_FILE, 'w', encoding='utf-8', newline='\n') as f_cand:
        f_cand.write("source1_entity_id\tcandidate_entity_ids\n")

    with open(MATCH_OUT_FILE, 'w', encoding='utf-8', newline='\n') as f_match:
        f_match.write("source1_entity_id\tmatched_entity_ids\n")

    total_candidates_all = 0
    total_matches_all = 0
    zero_matches_all = 0

    # 3. Process Chunk by Chunk
    for chunk_idx in range(num_chunks):
        t_chunk = time.time()
        start_row = chunk_idx * CHUNK_SIZE
        end_row = min(start_row + CHUNK_SIZE, total_s1)
        chunk_s1_count = end_row - start_row
        print(f"\n{'='*30} Chunk {chunk_idx + 1}/{num_chunks} ({start_row:,} to {end_row:,}, {chunk_s1_count:,} entities) {'='*30}")

        # Load S1 slice
        s1_slice = []
        s1_ids_order = []
        with open(S1_FILE, 'r', encoding='utf-8') as f:
            next(f)
            for i, line in enumerate(f):
                if i < start_row: continue
                if i >= end_row: break
                parts = line.rstrip('\r\n').split('\t')
                if len(parts) >= 4:
                    s1_slice.append((parts[0], parts[1], parts[2], parts[3]))
                    s1_ids_order.append(parts[0])

        # Build in-memory index for this chunk
        s1_exact_map = defaultdict(list)
        s1_addr_num_map = defaultdict(list)
        s1_skel_map = defaultdict(list)
        s1_tokens_set = set()
        s1_pair_map = defaultdict(list)
        s1_meta = {}

        for sid, name, addr, country in s1_slice:
            norm_n, n_toks = normalize_text(name)
            norm_a, a_toks = normalize_text(addr)
            has_digits = any(c.isdigit() for c in addr)
            nums = set(RE_DIGITS.findall(addr)) if has_digits else set()
            ng = get_3grams(norm_a)
            skel = get_consonant_skel(norm_n)

            s1_meta[sid] = (
                norm_n,
                set(n_toks),
                len(n_toks),
                norm_a,
                set(a_toks),
                len(a_toks),
                nums,
                ng,
                country
            )

            for t in n_toks:
                s1_tokens_set.add(t)

            if len(n_toks) >= 2:
                for p in itertools.combinations(sorted(set(n_toks)), 2):
                    s1_pair_map[(country, p)].append(sid)

            if norm_n:
                s1_exact_map[(country, norm_n)].append(sid)

            if has_digits:
                for num in nums:
                    if len(num) >= 4:
                        s1_addr_num_map[(country, num)].append(sid)

            if skel and len(skel) >= 4:
                s1_skel_map[(country, skel)].append(sid)

        # Candidate collectors for this chunk
        s1_cands_s2 = defaultdict(dict)
        s1_cands_s3 = defaultdict(dict)
        cand_meta = {}

        # Stream S2 and S3
        for src_file, src_name, src_code, s1_cands in [(S2_FILE, 'S2', 0, s1_cands_s2), (S3_FILE, 'S3', 1, s1_cands_s3)]:
            t_src = time.time()
            with open(src_file, 'r', encoding='utf-8') as f:
                next(f)
                for line in f:
                    parts = line.rstrip('\r\n').split('\t')
                    if len(parts) < 4: continue
                    eid, name, addr, country = parts[0], parts[1], parts[2], parts[3]

                    norm_n, n_toks = normalize_text(name)
                    has_digits = any(c.isdigit() for c in addr)
                    nums = set(RE_DIGITS.findall(addr)) if has_digits else set()

                    matched_sids = {}

                    # 1. Exact Name match (Priority 100)
                    if norm_n:
                        sids = s1_exact_map.get((country, norm_n))
                        if sids:
                            for sid in sids:
                                matched_sids[sid] = 100

                    # 2. Token pair overlap (Priority 70)
                    rel_toks = [t for t in n_toks if t in s1_tokens_set]
                    if len(rel_toks) >= 2:
                        for p in itertools.combinations(sorted(set(rel_toks)), 2):
                            sids = s1_pair_map.get((country, p))
                            if sids:
                                for sid in sids:
                                    matched_sids[sid] = max(matched_sids.get(sid, 0), 70)

                    # 3. 4+ Digit Address Number match (Priority 50-80)
                    if has_digits:
                        for num in nums:
                            if len(num) >= 4:
                                sids = s1_addr_num_map.get((country, num))
                                if sids:
                                    for sid in sids:
                                        sm = s1_meta[sid]
                                        if sm[1] and set(n_toks) and len(sm[1] & set(n_toks)) > 0:
                                            matched_sids[sid] = max(matched_sids.get(sid, 0), 80)
                                        else:
                                            matched_sids[sid] = max(matched_sids.get(sid, 0), 50)

                    # 4. Consonant skeleton match (Priority 40)
                    skel = get_consonant_skel(norm_n)
                    if skel and len(skel) >= 4:
                        sids = s1_skel_map.get((country, skel))
                        if sids:
                            for sid in sids:
                                matched_sids[sid] = max(matched_sids.get(sid, 0), 40)

                    # Store candidates up to MAX_CANDS_PER_SOURCE budget
                    if matched_sids:
                        for sid, score in matched_sids.items():
                            c_pool = s1_cands[sid]
                            if len(c_pool) < MAX_CANDS_PER_SOURCE or score > min(c_pool.values()):
                                if len(c_pool) >= MAX_CANDS_PER_SOURCE:
                                    min_k = min(c_pool, key=c_pool.get)
                                    del c_pool[min_k]
                                c_pool[eid] = score
                                if eid not in cand_meta:
                                    norm_a, a_toks = normalize_text(addr)
                                    cand_meta[eid] = (
                                        norm_n,
                                        set(n_toks),
                                        len(n_toks),
                                        norm_a,
                                        set(a_toks),
                                        len(a_toks),
                                        nums,
                                        country,
                                        src_code
                                    )

            print(f"    Streamed {src_name} in {time.time()-t_src:.1f}s")

        # Free indexing structures
        del s1_exact_map, s1_addr_num_map, s1_skel_map, s1_pair_map, s1_tokens_set

        # Build candidate pairs list for this chunk
        chunk_pairs = []
        for sid in s1_ids_order:
            for eid in s1_cands_s2.get(sid, {}):
                chunk_pairs.append((sid, eid))
            for eid in s1_cands_s3.get(sid, {}):
                chunk_pairs.append((sid, eid))

        num_chunk_pairs = len(chunk_pairs)
        print(f"    Candidate pairs in chunk: {num_chunk_pairs:,}")

        # Compute features and run LightGBM inference
        if num_chunk_pairs > 0:
            t_feat = time.time()
            X_base = np.zeros((num_chunk_pairs, 27), dtype=np.float32)

            for p_idx, (sid, eid) in enumerate(chunk_pairs):
                sm = s1_meta[sid]
                cm = cand_meta[eid]

                exact_n = 1.0 if (sm[0] == cm[0] and sm[0] != '') else 0.0
                char_sim_n = levenshtein_sim(sm[0], cm[0])
                tok_jacc_n = jaccard_sets(sm[1], cm[1])
                overlap_n = len(sm[1] & cm[1])
                min_len_n = min(sm[2], cm[2])
                contain_n = overlap_n / min_len_n if min_len_n > 0 else 0.0
                len_diff_n = abs(len(sm[0]) - len(cm[0]))
                max_len_n = max(len(sm[0]), len(cm[0]))
                len_ratio_n = min(len(sm[0]), len(cm[0])) / max_len_n if max_len_n > 0 else 0.0
                c3g_jacc = jaccard_sets(get_3grams(sm[0]), get_3grams(cm[0]))

                s1_has_a = 1.0 if sm[3] else 0.0
                cand_has_a = 1.0 if cm[3] else 0.0
                both_have_a = 1.0 if (sm[3] and cm[3]) else 0.0

                exact_a = 1.0 if (both_have_a and sm[3] == cm[3]) else 0.0
                char_sim_a = levenshtein_sim(sm[3], cm[3]) if both_have_a else 0.0
                tok_jacc_a = jaccard_sets(sm[4], cm[4]) if both_have_a else 0.0
                overlap_a = len(sm[4] & cm[4]) if both_have_a else 0
                min_len_a = min(sm[5], cm[5]) if both_have_a else 0
                contain_a = overlap_a / min_len_a if min_len_a > 0 else 0.0

                num_inter = len(sm[6] & cm[6]) if both_have_a else 0
                num_overlap = 1.0 if num_inter > 0 else 0.0
                len_diff_a = abs(len(sm[3]) - len(cm[3])) if both_have_a else 0.0
                max_len_a = max(len(sm[3]), len(cm[3])) if both_have_a else 0
                len_ratio_a = min(len(sm[3]), len(cm[3])) / max_len_a if max_len_a > 0 else 0.0

                country_match = 1.0 if sm[8] == cm[7] else 0.0
                if sm[8] == 'US' and cm[7] == 'US':
                    c_pair = 0.0
                elif sm[8] == 'India' and cm[7] == 'India':
                    c_pair = 1.0
                else:
                    c_pair = 2.0  # Open-set (e.g. France)

                X_base[p_idx, 0] = exact_n
                X_base[p_idx, 1] = char_sim_n
                X_base[p_idx, 2] = tok_jacc_n
                X_base[p_idx, 3] = overlap_n
                X_base[p_idx, 4] = contain_n
                X_base[p_idx, 5] = len_diff_n
                X_base[p_idx, 6] = len_ratio_n
                X_base[p_idx, 7] = c3g_jacc
                X_base[p_idx, 8] = s1_has_a
                X_base[p_idx, 9] = cand_has_a
                X_base[p_idx, 10] = both_have_a
                X_base[p_idx, 11] = exact_a
                X_base[p_idx, 12] = char_sim_a
                X_base[p_idx, 13] = tok_jacc_a
                X_base[p_idx, 14] = overlap_a
                X_base[p_idx, 15] = contain_a
                X_base[p_idx, 16] = num_overlap
                X_base[p_idx, 17] = num_inter
                X_base[p_idx, 18] = len_diff_a
                X_base[p_idx, 19] = len_ratio_a
                X_base[p_idx, 20] = country_match
                X_base[p_idx, 21] = c_pair
                X_base[p_idx, 22] = float(cm[8]) # source
                X_base[p_idx, 23] = float(sm[2])
                X_base[p_idx, 24] = float(cm[2])
                X_base[p_idx, 25] = float(sm[5])
                X_base[p_idx, 26] = float(cm[5])

            # Stage 1 prediction -> base_prob
            base_probs = bst_base.predict(X_base)

            # Group indices by S1 for Category D features
            s1_indices = defaultdict(list)
            for p_idx, (sid, eid) in enumerate(chunk_pairs):
                s1_indices[sid].append(p_idx)

            # Build 60-feature matrix for Model V2
            X_v2 = np.zeros((num_chunk_pairs, 60), dtype=np.float32)
            X_v2[:, :27] = X_base
            X_v2[:, 27] = base_probs

            for sid, indices in s1_indices.items():
                p_group = base_probs[indices]
                max_p = np.max(p_group)
                mean_p = np.mean(p_group)
                std_p = np.std(p_group)
                sorted_p = np.sort(p_group)[::-1]
                second_p = sorted_p[1] if len(sorted_p) > 1 else 0.0
                cand_count = float(len(indices))
                ranks_s1 = np.argsort(np.argsort(-p_group)) + 1.0

                for i_pos, p_idx in enumerate(indices):
                    # Category A: Name Robustness
                    n_ov = X_base[p_idx, 3]
                    n_s1_toks = max(1.0, X_base[p_idx, 23])
                    n_c_toks = max(1.0, X_base[p_idx, 24])
                    char_sim_n = X_base[p_idx, 1]
                    tok_jacc_n = X_base[p_idx, 2]

                    X_v2[p_idx, 28] = n_ov / n_s1_toks
                    X_v2[p_idx, 29] = n_ov / n_c_toks
                    X_v2[p_idx, 30] = 2.0 * n_ov / (n_s1_toks + n_c_toks)
                    X_v2[p_idx, 31] = char_sim_n - tok_jacc_n
                    X_v2[p_idx, 32] = 1.0 if char_sim_n >= 0.90 else 0.0
                    X_v2[p_idx, 33] = 1.0 if char_sim_n >= 0.80 else 0.0
                    X_v2[p_idx, 34] = 1.0 if tok_jacc_n >= 0.75 else 0.0

                    # Category B: Address Robustness
                    a_ov = X_base[p_idx, 14]
                    a_s1_toks = max(1.0, X_base[p_idx, 25])
                    a_c_toks = max(1.0, X_base[p_idx, 26])
                    char_sim_a = X_base[p_idx, 12]
                    tok_jacc_a = X_base[p_idx, 13]
                    num_inter = X_base[p_idx, 17]

                    X_v2[p_idx, 35] = a_ov / a_s1_toks
                    X_v2[p_idx, 36] = a_ov / a_c_toks
                    X_v2[p_idx, 37] = 2.0 * a_ov / (a_s1_toks + a_c_toks)
                    X_v2[p_idx, 38] = 1.0 if char_sim_a >= 0.85 else 0.0
                    X_v2[p_idx, 39] = 1.0 if char_sim_a >= 0.70 else 0.0
                    X_v2[p_idx, 40] = 1.0 if num_inter >= 1 else 0.0
                    X_v2[p_idx, 41] = 1.0 if num_inter >= 2 else 0.0
                    X_v2[p_idx, 42] = num_inter / a_s1_toks

                    # Category C: Interactions
                    X_v2[p_idx, 43] = 1.0 if (char_sim_n >= 0.80 and char_sim_a < 0.40) else 0.0
                    X_v2[p_idx, 44] = 1.0 if (char_sim_n < 0.60 and char_sim_a >= 0.70) else 0.0
                    X_v2[p_idx, 45] = 1.0 if (X_base[p_idx, 0] == 1.0 and X_base[p_idx, 11] == 0.0) else 0.0
                    X_v2[p_idx, 46] = char_sim_n - char_sim_a
                    X_v2[p_idx, 47] = char_sim_n * char_sim_a
                    X_v2[p_idx, 48] = tok_jacc_n * tok_jacc_a
                    X_v2[p_idx, 49] = char_sim_n * X_base[p_idx, 16]
                    X_v2[p_idx, 50] = char_sim_a * X_base[p_idx, 16]
                    X_v2[p_idx, 51] = X_base[p_idx, 4] * X_base[p_idx, 15]
                    denom_harm = char_sim_n + char_sim_a + 1e-4
                    X_v2[p_idx, 52] = 2.0 * char_sim_n * char_sim_a / denom_harm

                    # Category D: Candidate-Relative Context
                    bp = base_probs[p_idx]
                    X_v2[p_idx, 53] = cand_count
                    X_v2[p_idx, 54] = float(ranks_s1[i_pos])
                    X_v2[p_idx, 55] = float(ranks_s1[i_pos])
                    X_v2[p_idx, 56] = bp - max_p
                    X_v2[p_idx, 57] = bp - second_p
                    X_v2[p_idx, 58] = bp / (max_p + 1e-5)
                    X_v2[p_idx, 59] = (bp - mean_p) / (std_p + 1e-5)

            # Stage 2 predictions
            v2_preds = bst_v2.predict(X_v2)

            # Map matches by S1
            s1_matches = defaultdict(list)
            for p_idx, (sid, eid) in enumerate(chunk_pairs):
                prob = v2_preds[p_idx]
                if prob >= THRESHOLD:
                    s1_matches[sid].append((eid, prob))

            del X_base, X_v2, base_probs, v2_preds
        else:
            s1_matches = {}

        # 4. Append to Output TSVs
        with open(CAND_OUT_FILE, 'a', encoding='utf-8', newline='\n') as f_cand, \
             open(MATCH_OUT_FILE, 'a', encoding='utf-8', newline='\n') as f_match:

            for sid in s1_ids_order:
                # Candidates
                s2_c = list(s1_cands_s2.get(sid, {}).keys())
                s3_c = list(s1_cands_s3.get(sid, {}).keys())
                all_c = s2_c + s3_c

                total_candidates_all += len(all_c)
                f_cand.write(f"{sid}\t{','.join(all_c)}\n")

                # Matches
                m_list_probs = s1_matches.get(sid, [])
                m_list_probs.sort(key=lambda x: x[1], reverse=True)
                cand_set = set(all_c)
                valid_matches = [m[0] for m in m_list_probs if m[0] in cand_set]

                if valid_matches:
                    f_match.write(f"{sid}\t{','.join(valid_matches)}\n")
                    total_matches_all += len(valid_matches)
                else:
                    f_match.write(f"{sid}\t\n")
                    zero_matches_all += 1

        print(f"  Chunk completed in {time.time()-t_chunk:.1f}s. Total matches so far: {total_matches_all:,}")

        # Free chunk memory
        del s1_slice, s1_meta, s1_cands_s2, s1_cands_s3, cand_meta, chunk_pairs, s1_matches
        gc.collect()

    total_time = time.time() - total_start
    cand_size_mb = CAND_OUT_FILE.stat().st_size / (1024 * 1024)
    match_size_mb = MATCH_OUT_FILE.stat().st_size / (1024 * 1024)

    print("\n" + "=" * 80)
    print("FULL-TEST INFERENCE PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"Total Runtime:                 {total_time/60:.2f} minutes ({total_time:.1f}s)")
    print(f"Number of S1 rows:             {total_s1:,}")
    print(f"Number of candidate pairs:     {total_candidates_all:,}")
    print(f"Number of predicted matches:   {total_matches_all:,}")
    print(f"S1 with zero predicted matches:{zero_matches_all:,} ({zero_matches_all/total_s1:.2%})")
    print(f"Model used:                    matcher_blocking_v2_10k.txt")
    print(f"Threshold used:                {THRESHOLD}")
    print(f"candidate_pairs.tsv size:      {cand_size_mb:.2f} MB")
    print(f"matching_results.tsv size:     {match_size_mb:.2f} MB")
    print("=" * 80)

    # 5. Run Official Submission Validator
    print("\n[Step 5] Running Official Submission Validator...")
    cmd = [
        sys.executable,
        str(ROOT / "utils" / "validate_submission.py"),
        "--matching", str(MATCH_OUT_FILE),
        "--candidate", str(CAND_OUT_FILE),
        "--test-dir", str(TEST_DIR)
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print("VALIDATION ERROR OCCURRED:")
        print(res.stderr)
        sys.exit(1)
    else:
        print("ALL SUBMISSION VALIDATION CHECKS PASSED PERFECTLY!")

if __name__ == '__main__':
    main()
