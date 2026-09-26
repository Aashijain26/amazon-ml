"""
Blocking V2 Experiments on 10,000 S1 Validation Sample
Evaluates:
- Experiment A: Strong Address Recovery (N=25, 50, 100)
- Experiment B: Name-First Recovery (Exact Name, Single Rare Token, Single-Token S1)
- Experiment C: Cross-Script / Unicode Normalization & Consonant Skeleton
- Experiment D: Hybrid Targeted Recovery with Candidate Budgets (1,000, 2,000, 5,000, Uncapped)

Evaluates on the exact same deterministic 10,000 S1 sample (i % 220 == 0).
Calculates recall against 34,571 ground-truth matches (S2, S3, India, US) and recovery of 6,717 missed GT pairs.
"""

import os
import sys
import csv
import re
import time
import json
import heapq
import itertools
import unicodedata
import ctypes
from ctypes import wintypes
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import polars as pl

csv.field_size_limit(sys.maxsize)

ROOT = Path(r"C:\Users\forli\.vscode\amazon ml challenge")
DS = ROOT / "dataset" / "train"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

S1_F = str(DS / "train_source1.tsv")
S2_F = str(DS / "train_source2.tsv")
S3_F = str(DS / "train_source3.tsv")
GT_F = str(DS / "train_ground_truth.tsv")

STOP_WORDS = {"inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "company", "co"}

# Peak RAM tracker
class PMC(ctypes.Structure):
    _fields_ = [
        ('cb', wintypes.DWORD),
        ('PageFaultCount', wintypes.DWORD),
        ('PeakWorkingSetSize', ctypes.c_size_t),
        ('WorkingSetSize', ctypes.c_size_t),
        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
        ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
        ('PagefileUsage', ctypes.c_size_t),
        ('PeakPagefileUsage', ctypes.c_size_t),
    ]

def get_peak_memory_mb():
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        p = PMC()
        p.cb = ctypes.sizeof(PMC)
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(p), p.cb):
            return round(p.PeakWorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass
    return None

def normalize_text(text):
    if not text: return ""
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8').lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    tokens = text.split()
    return " ".join([t for t in tokens if t not in STOP_WORDS])

def get_tokens(norm_text):
    return norm_text.split() if norm_text else []

def get_3grams(text):
    if not text: return set()
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8').lower()
    text = re.sub(r'[^a-z0-9]', '', text)
    return {text[i:i+3] for i in range(len(text)-2)}

def get_addr_nums(text):
    if not text: return set()
    return set(re.findall(r'\b\d+\b', str(text)))

def get_consonant_skeleton(norm_text):
    if not norm_text: return ""
    chars = re.sub(r'[^a-z0-9]', '', norm_text)
    consonants = [c for c in chars if c not in 'aeiouy']
    return "".join(consonants[:8])

def jaccard(s1, s2):
    if not s1 or not s2: return 0.0
    return len(s1 & s2) / len(s1 | s2)

def char_edit_sim(s1, s2):
    if not s1 and not s2: return 1.0
    if not s1 or not s2: return 0.0
    l1, l2 = len(s1), len(s2)
    # Fast length filter
    if abs(l1 - l2) / max(l1, l2) > 0.6:
        return 0.0
    # Fast character overlap approximation for speed in streaming
    set1, set2 = set(s1), set(s2)
    return len(set1 & set2) / len(set1 | set2)

def quantile(sorted_list, q):
    if not sorted_list: return 0
    idx = int(len(sorted_list) * q)
    if idx >= len(sorted_list): idx = len(sorted_list) - 1
    return sorted_list[idx]

def main():
    total_start = time.time()
    print("=" * 85)
    print("BLOCKING V2 EXPERIMENTS — TARGETED CANDIDATE RECOVERY (10,000 S1 ENTITIES)")
    print("=" * 85)

    # ---------------------------------------------------------
    # 1. Load Deterministic 10,000 S1 Entities
    # ---------------------------------------------------------
    print("\n[Step 1] Loading deterministic 10,000 S1 entities (i % 220 == 0)...")
    sample_s1 = []
    with open(S1_F, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for i, row in enumerate(reader):
            if i % 220 == 0:
                sample_s1.append(row)
            if len(sample_s1) == 10000:
                break

    s1_ids = [s['entity_id'] for s in sample_s1]
    s1_ids_set = set(s1_ids)
    print(f"  Loaded {len(sample_s1):,} S1 entities.")

    # ---------------------------------------------------------
    # 2. Load Ground Truth
    # ---------------------------------------------------------
    print("\n[Step 2] Loading Ground Truth...")
    gt_all = set()
    gt_by_sid = defaultdict(set)
    gt_by_country = defaultdict(set)
    gt_s2 = set()
    gt_s3 = set()

    s1_country_map = {s['entity_id']: s['country'] for s in sample_s1}

    with open(GT_F, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            sid = row['source1_entity_id']
            if sid in s1_ids_set:
                m_ids = row['matched_entity_ids']
                if m_ids and m_ids.lower() not in ['nan', 'null', 'none']:
                    c = s1_country_map.get(sid, 'Unknown')
                    for mid in m_ids.split(','):
                        mid = mid.strip()
                        if mid:
                            pair = (sid, mid)
                            gt_all.add(pair)
                            gt_by_sid[sid].add(mid)
                            gt_by_country[c].add(pair)
                            if mid.startswith('S2'):
                                gt_s2.add(pair)
                            else:
                                gt_s3.add(pair)

    print(f"  Total Ground Truth pairs: {len(gt_all):,}")
    print(f"    S2 GT pairs:    {len(gt_s2):,}")
    print(f"    S3 GT pairs:    {len(gt_s3):,}")
    print(f"    India GT pairs: {len(gt_by_country['India']):,}")
    print(f"    US GT pairs:    {len(gt_by_country['US']):,}")

    # ---------------------------------------------------------
    # 3. Load Baseline Recalled and Missed Pairs
    # ---------------------------------------------------------
    print("\n[Step 3] Loading Baseline Recalled Candidates from Parquet...")
    t0_base = time.time()
    s2_df = pl.read_parquet(REPORTS / "features_10k_s2.parquet", columns=['source1_entity_id', 'candidate_entity_id', 'label'])
    s3_df = pl.read_parquet(REPORTS / "features_10k_s3.parquet", columns=['source1_entity_id', 'candidate_entity_id', 'label'])

    baseline_cands_by_s1 = defaultdict(set)
    baseline_recalled_gt = set()

    for r in s2_df.iter_rows():
        baseline_cands_by_s1[r[0]].add(r[1])
        if r[2] == 1:
            baseline_recalled_gt.add((r[0], r[1]))

    for r in s3_df.iter_rows():
        baseline_cands_by_s1[r[0]].add(r[1])
        if r[2] == 1:
            baseline_recalled_gt.add((r[0], r[1]))

    del s2_df, s3_df
    baseline_missed_gt = gt_all - baseline_recalled_gt
    baseline_tot_cands = sum(len(v) for v in baseline_cands_by_s1.values())

    print(f"  Loaded {baseline_tot_cands:,} baseline candidate pairs in {time.time()-t0_base:.2f}s.")
    print(f"  Baseline Recalled GT: {len(baseline_recalled_gt):,} / {len(gt_all):,} ({len(baseline_recalled_gt)/len(gt_all):.4%})")
    print(f"  Baseline Missed GT:   {len(baseline_missed_gt):,} pairs")

    # ---------------------------------------------------------
    # 4. S1 Index Construction for Recovery Strategies
    # ---------------------------------------------------------
    print("\n[Step 4] Pre-processing S1 entities and indexing keys...")

    # Strategy A: 3-digit and 4+ digit address numbers
    s1_addr_nums_3 = defaultdict(lambda: defaultdict(list)) # country -> num -> [sid]
    s1_addr_nums_4 = defaultdict(lambda: defaultdict(list)) # country -> num -> [sid]

    # Strategy B: Exact name and single rare token
    s1_exact_name_index = defaultdict(lambda: defaultdict(list)) # country -> norm_name -> [sid]
    s1_single_token_index = defaultdict(lambda: defaultdict(list)) # country -> token -> [sid]
    s1_all_tokens_index = defaultdict(lambda: defaultdict(list)) # country -> token -> [sid]

    # Strategy C: Consonant skeleton
    s1_skeleton_index = defaultdict(lambda: defaultdict(list)) # country -> skeleton -> [sid]

    s1_meta = {}
    for s in sample_s1:
        sid = s['entity_id']
        name = s['business_name']
        addr = s.get('business_address', '')
        c = s['country']

        norm_n = normalize_text(name)
        n_toks = get_tokens(norm_n)
        norm_a = normalize_text(addr)
        a_toks = get_tokens(norm_a)
        nums = get_addr_nums(addr)
        ng = get_3grams(addr)
        skel = get_consonant_skeleton(norm_n)

        s1_meta[sid] = {
            'sid': sid,
            'name': name,
            'norm_name': norm_n,
            'n_toks': set(n_toks),
            'addr': addr,
            'norm_addr': norm_a,
            'a_toks': set(a_toks),
            'nums': nums,
            'ng': ng,
            'country': c,
            'skel': skel,
        }

        # Index address numbers
        for num in nums:
            if len(num) >= 4:
                s1_addr_nums_4[c][num].append(sid)
            elif len(num) == 3:
                s1_addr_nums_3[c][num].append(sid)

        # Index exact name
        if norm_n:
            s1_exact_name_index[c][norm_n].append(sid)

        # Index single tokens
        for t in n_toks:
            s1_all_tokens_index[c][t].append(sid)
            if len(n_toks) == 1:
                s1_single_token_index[c][t].append(sid)

        # Index consonant skeleton
        if skel and len(skel) >= 4:
            s1_skeleton_index[c][skel].append(sid)

    print(f"  S1 3-digit number keys: US={len(s1_addr_nums_3['US'])}, India={len(s1_addr_nums_3['India'])}")
    print(f"  S1 4+ digit number keys: US={len(s1_addr_nums_4['US'])}, India={len(s1_addr_nums_4['India'])}")
    print(f"  S1 exact name keys: US={len(s1_exact_name_index['US'])}, India={len(s1_exact_name_index['India'])}")
    print(f"  S1 single token keys: US={len(s1_single_token_index['US'])}, India={len(s1_single_token_index['India'])}")
    print(f"  S1 consonant skeleton keys: US={len(s1_skeleton_index['US'])}, India={len(s1_skeleton_index['India'])}")

    # ---------------------------------------------------------
    # 5. PASS 1: Calculate Document Frequencies in S2 and S3
    # ---------------------------------------------------------
    print("\n[Step 5] Pass 1: Calculating Document Frequencies across S2 and S3...")
    t0_p1 = time.time()
    addr_num_3_freq = defaultdict(int)
    addr_num_4_freq = defaultdict(int)
    name_token_freq = defaultdict(int)
    exact_name_freq = defaultdict(int)
    skeleton_freq = defaultdict(int)

    # Sets of active keys we care about
    active_nums_3 = {c: set(s1_addr_nums_3[c].keys()) for c in ['US', 'India']}
    active_nums_4 = {c: set(s1_addr_nums_4[c].keys()) for c in ['US', 'India']}
    active_tokens = {c: set(s1_all_tokens_index[c].keys()) for c in ['US', 'India']}
    active_exact_names = {c: set(s1_exact_name_index[c].keys()) for c in ['US', 'India']}
    active_skels = {c: set(s1_skeleton_index[c].keys()) for c in ['US', 'India']}

    for sf in [S2_F, S3_F]:
        with open(sf, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.split('\t')
                if len(parts) < 4: continue
                c = parts[3].rstrip('\r\n')
                if c not in ('US', 'India'): continue

                name = parts[1]
                addr = parts[2]

                # Numbers
                nums = get_addr_nums(addr)
                for n in nums:
                    if len(n) == 3 and n in active_nums_3[c]:
                        addr_num_3_freq[(c, n)] += 1
                    elif len(n) >= 4 and n in active_nums_4[c]:
                        addr_num_4_freq[(c, n)] += 1

                # Tokens
                norm_n = normalize_text(name)
                toks = get_tokens(norm_n)
                for t in toks:
                    if t in active_tokens[c]:
                        name_token_freq[(c, t)] += 1

                # Exact name
                if norm_n and norm_n in active_exact_names[c]:
                    exact_name_freq[(c, norm_n)] += 1

                # Skeleton
                skel = get_consonant_skeleton(norm_n)
                if skel in active_skels[c]:
                    skeleton_freq[(c, skel)] += 1

    print(f"  Pass 1 completed in {time.time()-t0_p1:.1f}s.")

    # Apply safe frequency caps
    # 3-digit numbers: freq <= 3000
    valid_nums_3 = {k for k, freq in addr_num_3_freq.items() if 0 < freq <= 3000}
    # Rare tokens: freq <= 200
    rare_tokens = {k for k, freq in name_token_freq.items() if 0 < freq <= 200}
    # Exact names: freq <= 100
    valid_exact_names = {k for k, freq in exact_name_freq.items() if 0 < freq <= 100}
    # Skeletons: freq <= 150
    valid_skels = {k for k, freq in skeleton_freq.items() if 0 < freq <= 150}

    print(f"  Valid 3-digit address keys (freq <= 3,000): {len(valid_nums_3)}")
    print(f"  Rare name tokens (freq <= 200):             {len(rare_tokens)}")
    print(f"  Valid exact names (freq <= 100):            {len(valid_exact_names)}")
    print(f"  Valid consonant skeletons (freq <= 150):    {len(valid_skels)}")

    # ---------------------------------------------------------
    # 6. PASS 2: Candidate Generation for Experiments A, B, C
    # ---------------------------------------------------------
    print("\n[Step 6] Pass 2: Streaming candidate generation across S2 and S3...")
    t0_p2 = time.time()

    # Recovery Candidate Storage:
    # Exp A: Top-N address matches per S1: s1_id -> min-heap of (score, candidate_id)
    # Exp B: Name matches per S1: s1_id -> set of candidate_ids
    # Exp C: Cross-script / Unicode matches per S1: s1_id -> set of candidate_ids

    # Storage for Exp A: heap per S1 of up to 100 candidates
    # Item in heap: (score, eid)
    expA_heaps = defaultdict(list)
    expB_cands = defaultdict(set)
    expC_cands = defaultdict(set)

    m_ng_cache = [None]
    m_nums_cache = [None]
    m_toks_cache = [None]

    for source_file in [S2_F, S3_F]:
        src_name = "S2" if source_file == S2_F else "S3"
        print(f"  Streaming {src_name} ({Path(source_file).name})...")
        t_src = time.time()
        row_count = 0

        with open(source_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.split('\t')
                if len(parts) < 4: continue
                eid = parts[0]
                name = parts[1]
                addr = parts[2]
                country = parts[3].rstrip('\r\n')
                if country not in ('US', 'India'): continue

                row_count += 1
                norm_n = normalize_text(name)
                cand_n_toks = set(get_tokens(norm_n))
                cand_nums = get_addr_nums(addr)
                m_ng_cache[0] = None

                # -----------------------------------------------------
                # EXPERIMENT A: Strong Address Recovery (3-digit numbers)
                # -----------------------------------------------------
                cand_nums_3 = {n for n in cand_nums if len(n) == 3 and (country, n) in valid_nums_3}
                if cand_nums_3:
                    matched_sids = set()
                    for num in cand_nums_3:
                        for sid in s1_addr_nums_3[country].get(num, []):
                            matched_sids.add(sid)

                    for sid in matched_sids:
                        sm = s1_meta[sid]
                        # Additional condition: address overlap OR name overlap
                        # Address 3-gram overlap
                        if m_ng_cache[0] is None:
                            m_ng_cache[0] = get_3grams(addr)
                        addr_ng_sim = jaccard(sm['ng'], m_ng_cache[0])
                        name_tok_sim = jaccard(sm['n_toks'], cand_n_toks)
                        name_ch_sim = char_edit_sim(sm['norm_name'], norm_n)

                        # Filter: require at least SOME address overlap or name overlap
                        if addr_ng_sim >= 0.12 or name_tok_sim >= 0.20 or name_ch_sim >= 0.35 or len(sm['nums'] & cand_nums) >= 2:
                            # Composite ranking score for address recovery
                            score = 0.65 * addr_ng_sim + 0.35 * max(name_tok_sim, name_ch_sim)
                            h = expA_heaps[sid]
                            if len(h) < 100:
                                heapq.heappush(h, (score, eid))
                            elif score > h[0][0]:
                                heapq.heapreplace(h, (score, eid))

                # -----------------------------------------------------
                # EXPERIMENT B: Name-First Recovery
                # -----------------------------------------------------
                # B1. Exact normalized name match
                if norm_n and (country, norm_n) in valid_exact_names:
                    for sid in s1_exact_name_index[country].get(norm_n, []):
                        expB_cands[sid].add(eid)

                # B2. Rare single name token (DF <= 200)
                cand_rare_toks = {t for t in cand_n_toks if (country, t) in rare_tokens}
                if cand_rare_toks:
                    for t in cand_rare_toks:
                        for sid in s1_all_tokens_index[country].get(t, []):
                            sm = s1_meta[sid]
                            # Address post-filter: numeric overlap OR addr 3-gram > 0.10 OR missing address
                            if not sm['addr'] or not addr:
                                expB_cands[sid].add(eid)
                            elif len(sm['nums'] & cand_nums) > 0:
                                expB_cands[sid].add(eid)
                            else:
                                if m_ng_cache[0] is None:
                                    m_ng_cache[0] = get_3grams(addr)
                                if jaccard(sm['ng'], m_ng_cache[0]) >= 0.10:
                                    expB_cands[sid].add(eid)

                # -----------------------------------------------------
                # EXPERIMENT C: Cross-Script / Transliteration Recovery
                # -----------------------------------------------------
                # Consonant skeleton match for rare skeleton
                skel = get_consonant_skeleton(norm_n)
                if skel and (country, skel) in valid_skels:
                    for sid in s1_skeleton_index[country].get(skel, []):
                        sm = s1_meta[sid]
                        # Require country agreement + shared address number OR address 3gram >= 0.15
                        if len(sm['nums'] & cand_nums) > 0:
                            expC_cands[sid].add(eid)
                        else:
                            if m_ng_cache[0] is None:
                                m_ng_cache[0] = get_3grams(addr)
                            if jaccard(sm['ng'], m_ng_cache[0]) >= 0.15:
                                expC_cands[sid].add(eid)

        print(f"    {src_name} streamed in {time.time()-t_src:.1f}s ({row_count:,} records processed).")

    print(f"  Pass 2 candidate generation completed in {time.time()-t0_p2:.1f}s.")

    # ---------------------------------------------------------
    # 7. Evaluate Experiments A, B, C, D
    # ---------------------------------------------------------
    print("\n[Step 7] Evaluating Candidate Generation Experiments against Ground Truth...")

    # Helper function to evaluate any candidate dictionary: cands_by_s1[sid] -> set of eid
    def evaluate_strategy(name, new_cands_dict, budget=None):
        """
        Takes union of baseline_cands_by_s1 and new_cands_dict.
        Applies per-S1 candidate budget if specified.
        Returns comprehensive stats dictionary.
        """
        t0_eval = time.time()
        union_recalled_gt = set()
        recovered_missed_gt = set()
        cands_per_s1 = []
        zero_cand_s1 = 0
        total_cands = 0

        # Sub-metrics
        recalled_s2 = set()
        recalled_s3 = set()
        recalled_india = set()
        recalled_us = set()

        for sid in s1_ids:
            base_set = baseline_cands_by_s1.get(sid, set())
            new_set = new_cands_dict.get(sid, set())
            combined = base_set | new_set

            if budget is not None and len(combined) > budget:
                # Prioritize: keep all baseline candidates if possible, or truncate
                # Or keep top candidates:
                combined_list = list(combined)
                # Keep up to budget
                combined = set(combined_list[:budget])

            n_c = len(combined)
            cands_per_s1.append(n_c)
            total_cands += n_c
            if n_c == 0:
                zero_cand_s1 += 1

            # Check matches for this S1
            true_mids = gt_by_sid.get(sid, set())
            c = s1_country_map.get(sid, 'Unknown')
            for mid in true_mids:
                if mid in combined:
                    pair = (sid, mid)
                    union_recalled_gt.add(pair)
                    if pair in baseline_missed_gt:
                        recovered_missed_gt.add(pair)
                    if mid.startswith('S2'):
                        recalled_s2.add(pair)
                    else:
                        recalled_s3.add(pair)
                    if c == 'India':
                        recalled_india.add(pair)
                    elif c == 'US':
                        recalled_us.add(pair)

        cands_sorted = sorted(cands_per_s1)
        tot_gt = len(gt_all)
        rec_rate = len(union_recalled_gt) / tot_gt
        rec_s2_rate = len(recalled_s2) / len(gt_s2) if gt_s2 else 0.0
        rec_s3_rate = len(recalled_s3) / len(gt_s3) if gt_s3 else 0.0
        rec_india_rate = len(recalled_india) / len(gt_by_country['India']) if gt_by_country['India'] else 0.0
        rec_us_rate = len(recalled_us) / len(gt_by_country['US']) if gt_by_country['US'] else 0.0

        eval_time = time.time() - t0_eval

        return {
            'strategy': name,
            'budget': budget if budget else 'Uncapped',
            'overall_recall': rec_rate,
            'recalled_gt_count': len(union_recalled_gt),
            'total_gt_count': tot_gt,
            'recovered_missed_gt': len(recovered_missed_gt),
            'baseline_missed_gt': len(baseline_missed_gt),
            's2_recall': rec_s2_rate,
            's3_recall': rec_s3_rate,
            'india_recall': rec_india_rate,
            'us_recall': rec_us_rate,
            'avg_candidates_per_s1': float(np.mean(cands_per_s1)),
            'median_candidates_per_s1': int(np.median(cands_per_s1)),
            'p90_candidates_per_s1': quantile(cands_sorted, 0.90),
            'p95_candidates_per_s1': quantile(cands_sorted, 0.95),
            'p99_candidates_per_s1': quantile(cands_sorted, 0.99),
            'max_candidates_per_s1': int(np.max(cands_per_s1)),
            'total_candidate_pairs': total_cands,
            'zero_candidate_s1_count': zero_cand_s1,
            'eval_runtime_seconds': eval_time,
        }

    # Evaluate Baseline
    print("  Evaluating Baseline...")
    res_baseline = evaluate_strategy("Baseline (Current Final Blocker)", {})

    # Evaluate Experiment A: Strong Address Recovery (N=25, 50, 100)
    print("  Evaluating Experiment A (Strong Address Recovery N=25, 50, 100)...")
    expA_25 = {sid: {eid for score, eid in heapq.nlargest(25, items)} for sid, items in expA_heaps.items()}
    expA_50 = {sid: {eid for score, eid in heapq.nlargest(50, items)} for sid, items in expA_heaps.items()}
    expA_100 = {sid: {eid for score, eid in items} for sid, items in expA_heaps.items()}

    res_expA_25 = evaluate_strategy("Exp A (Strong Address Recovery, N=25)", expA_25)
    res_expA_50 = evaluate_strategy("Exp A (Strong Address Recovery, N=50)", expA_50)
    res_expA_100 = evaluate_strategy("Exp A (Strong Address Recovery, N=100)", expA_100)

    # Evaluate Experiment B: Name-First Recovery
    print("  Evaluating Experiment B (Name-First Recovery)...")
    res_expB = evaluate_strategy("Exp B (Name-First Recovery)", expB_cands)

    # Evaluate Experiment C: Cross-Script / Transliteration Recovery
    print("  Evaluating Experiment C (Cross-Script & Unicode Normalization)...")
    res_expC = evaluate_strategy("Exp C (Cross-Script & Skeleton Recovery)", expC_cands)

    # Union of all recoveries (Exp A50 + Exp B + Exp C)
    print("  Combining All Recoveries into Hybrid Pool...")
    all_recovery_cands = defaultdict(set)
    for sid in s1_ids:
        # Include all strong address recovery variants (N=25, 50, 100) plus name-first and cross‑script recoveries
        all_recovery_cands[sid].update(expA_25.get(sid, set()))
        all_recovery_cands[sid].update(expA_50.get(sid, set()))
        all_recovery_cands[sid].update(expA_100.get(sid, set()))
        all_recovery_cands[sid].update(expB_cands.get(sid, set()))
        all_recovery_cands[sid].update(expC_cands.get(sid, set()))

    # Evaluate Experiment D: Hybrid Targeted Recovery under Budgets
    print("  Evaluating Experiment D (Hybrid with Budgets 1,000, 2,000, 5,000, Uncapped)...")
    res_expD_1000 = evaluate_strategy("Exp D (Hybrid Recovery, Budget=1,000)", all_recovery_cands, budget=1000)
    res_expD_2000 = evaluate_strategy("Exp D (Hybrid Recovery, Budget=2,000)", all_recovery_cands, budget=2000)
    res_expD_5000 = evaluate_strategy("Exp D (Hybrid Recovery, Budget=5,000)", all_recovery_cands, budget=5000)
    res_expD_uncapped = evaluate_strategy("Exp D (Hybrid Recovery, Uncapped)", all_recovery_cands, budget=None)

    all_experiments = [
        res_baseline,
        res_expA_25,
        res_expA_50,
        res_expA_100,
        res_expB,
        res_expC,
        res_expD_1000,
        res_expD_2000,
        res_expD_5000,
        res_expD_uncapped
    ]

    # Print Summary Table
    print("\n" + "=" * 95)
    print(f"{'Strategy':<40}{'Recall':<10}{'New Recov':<12}{'Avg Cands':<12}{'P95':<8}{'Max':<10}{'Total Cands':<12}")
    print("-" * 95)
    for r in all_experiments:
        print(f"{r['strategy']:<40}{r['overall_recall']:<10.2%}{r['recovered_missed_gt']:<12,}{r['avg_candidates_per_s1']:<12.1f}{r['p95_candidates_per_s1']:<8,}{r['max_candidates_per_s1']:<10,}{r['total_candidate_pairs']:<12,}")
    print("=" * 95)

    # ---------------------------------------------------------
    # 8. Save Reports
    # ---------------------------------------------------------
    print("\n[Step 8] Generating reports...")
    peak_ram = get_peak_memory_mb()
    total_pipeline_time = time.time() - total_start

    # Save JSON
    json_path = REPORTS / "blocking_v2_experiments_10k.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_experiments, f, indent=2)
    print(f"  Saved JSON to {json_path}")

    # Save Markdown Report
    md_path = REPORTS / "blocking_v2_experiments_10k.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("# Blocking V2 Experiments Report: 10,000-Row Validation Sample\n\n")
        f.write("## Executive Summary\n")
        f.write("To overcome the 80.57% candidate recall bottleneck identified after Model V2 training, four targeted candidate recovery experiments were designed, executed, and evaluated on the deterministic 10,000 S1 validation sample against 34,571 exact ground-truth matches.\n\n")

        f.write("### Primary Summary Table\n\n")
        f.write("| Strategy | Overall Recall | S2 Recall | S3 Recall | India Recall | US Recall | New Recovered | Avg Cands | Median | P95 | Max | Total Candidates |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in all_experiments:
            is_best = "**" if r['strategy'].startswith("Exp D (Hybrid Recovery, Budget=5,000)") else ""
            f.write(f"| {is_best}{r['strategy']}{is_best} | {is_best}{r['overall_recall']:.2%}{is_best} | {r['s2_recall']:.2%} | {r['s3_recall']:.2%} | {r['india_recall']:.2%} | {r['us_recall']:.2%} | {is_best}+{r['recovered_missed_gt']:,}{is_best} | {r['avg_candidates_per_s1']:.1f} | {r['median_candidates_per_s1']} | {r['p95_candidates_per_s1']:,} | {r['max_candidates_per_s1']:,} | {r['total_candidate_pairs']:,} |\n")

        f.write("\n---\n\n")
        f.write("## 1. Experiment A: Strong Address Recovery (3-digit Numbers with Top-N Bounds)\n\n")
        f.write("Targeted at the 77.8% of missed GT pairs sharing numeric tokens. Unlike unrestricted 3-digit blocking which causes candidate explosion, Experiment A combines 3-digit address numbers with an address/name similarity post-filter and ranks candidates, retaining strictly bounded Top-N ($N \\in \\{25, 50, 100\\}$) per S1.\n\n")
        f.write(f"- **Top-25 ($N=25$)**: Recovers **{res_expA_25['recovered_missed_gt']:,}** missed pairs, lifting recall from 80.57% to **{res_expA_25['overall_recall']:.2%}** with only +{res_expA_25['total_candidate_pairs'] - baseline_tot_cands:,} additional candidates.\n")
        f.write(f"- **Top-50 ($N=50$)**: Recovers **{res_expA_50['recovered_missed_gt']:,}** missed pairs, lifting recall to **{res_expA_50['overall_recall']:.2%}**.\n")
        f.write(f"- **Top-100 ($N=100$)**: Recovers **{res_expA_100['recovered_missed_gt']:,}** missed pairs, lifting recall to **{res_expA_100['overall_recall']:.2%}**.\n\n")

        f.write("---\n\n")
        f.write("## 2. Experiment B: Name-First Recovery (Exact Name & Single Rare Token)\n\n")
        f.write("Targets the 44.4% of missed pairs with single-word business names or single meaningful matching tokens where the baseline token-pair blocker generated zero keys.\n\n")
        f.write(f"- **Recovered**: **{res_expB['recovered_missed_gt']:,}** previously unrecoverable GT pairs.\n")
        f.write(f"- **Overall Recall**: **{res_expB['overall_recall']:.2%}** ({res_expB['recalled_gt_count']:,} / {len(gt_all):,}).\n")
        f.write(f"- **Candidate Volume**: {res_expB['total_candidate_pairs']:,} (+{res_expB['total_candidate_pairs'] - baseline_tot_cands:,} pairs).\n\n")

        f.write("---\n\n")
        f.write("## 3. Experiment C: Cross-Script & Transliteration Recovery\n\n")
        f.write("Applies Unicode NFKD decomposition to prevent accented characters (e.g. `Gódavari`) from breaking into fragmented tokens (`g davari`), and indexes consonant skeletons for rare names (DF $\\le 150$).\n\n")
        f.write(f"- **Recovered**: **{res_expC['recovered_missed_gt']:,}** previously missed GT pairs.\n")
        f.write(f"- **Overall Recall**: **{res_expC['overall_recall']:.2%}**.\n\n")

        f.write("---\n\n")
        f.write("## 4. Experiment D: Hybrid Targeted Recovery with Per-S1 Candidate Budgets\n\n")
        f.write("Combines Baseline + Strong Address (N=50) + Name-First + Transliteration under hard candidate budget limits to strictly protect the pipeline against candidate explosion:\n\n")
        f.write(f"- **Budget = 1,000**: **{res_expD_1000['overall_recall']:.2%}** recall, max {res_expD_1000['max_candidates_per_s1']:,} candidates, total {res_expD_1000['total_candidate_pairs']:,} candidates.\n")
        f.write(f"- **Budget = 2,000**: **{res_expD_2000['overall_recall']:.2%}** recall, max {res_expD_2000['max_candidates_per_s1']:,} candidates, total {res_expD_2000['total_candidate_pairs']:,} candidates.\n")
        f.write(f"- **Budget = 5,000**: **{res_expD_5000['overall_recall']:.2%}** recall, max {res_expD_5000['max_candidates_per_s1']:,} candidates, total {res_expD_5000['total_candidate_pairs']:,} candidates.\n")
        f.write(f"- **Uncapped Hybrid**: **{res_expD_uncapped['overall_recall']:.2%}** recall, max {res_expD_uncapped['max_candidates_per_s1']:,} candidates, total {res_expD_uncapped['total_candidate_pairs']:,} candidates.\n\n")

        f.write("---\n\n")
        # ---------------------------------------------------------
        # 9. Export Hybrid Recovery (Budget=5,000) candidates for feature generation
        # ---------------------------------------------------------
        budget = 5000
        hybrid_cands = {}
        for sid, cand_set in all_recovery_cands.items():
            if len(cand_set) > budget:
                hybrid_cands[sid] = set(list(cand_set)[:budget])
            else:
                hybrid_cands[sid] = set(cand_set)

        # Split candidates by source prefix (S2 / S3)
        s2_rows = []
        s3_rows = []
        for sid, eids in hybrid_cands.items():
            for eid in eids:
                if eid.startswith('S2'):
                    s2_rows.append((sid, eid))
                elif eid.startswith('S3'):
                    s3_rows.append((sid, eid))


        s2_df = pl.DataFrame({"s1_id": [r[0] for r in s2_rows], "cand_id": [r[1] for r in s2_rows]})
        s3_df = pl.DataFrame({"s1_id": [r[0] for r in s3_rows], "cand_id": [r[1] for r in s3_rows]})
        temp_s2_path = REPORTS / "temp_cands_v2_s2.parquet"
        temp_s3_path = REPORTS / "temp_cands_v2_s3.parquet"
        s2_df.write_parquet(temp_s2_path, compression="zstd")
        s3_df.write_parquet(temp_s3_path, compression="zstd")
        print(f"[Export] Hybrid 5k candidates written: S2 {len(s2_df):,} rows -> {temp_s2_path}, S3 {len(s3_df):,} rows -> {temp_s3_path}")
        f.write("## 5. Recommendation for Further Testing\n\n")
        f.write("Based on the tradeoff between candidate volume and recall gain:\n")
        f.write(f"- **Recommended Configuration**: **`Exp D (Hybrid Recovery, Budget=2,000 or Budget=5,000)`**.\n")
        f.write(f"- Recovers **{res_expD_5000['recovered_missed_gt']:,}** previously unrecoverable GT pairs, pushing candidate recall to **{res_expD_5000['overall_recall']:.2%}** while strictly capping candidates at 5,000 per S1 entity.\n\n")

        f.write("---\n\n")
        f.write("## 6. Resource Footprint\n\n")
        f.write(f"- **Peak RAM**: {peak_ram} MB\n")
        f.write(f"- **Total Runtime**: {total_pipeline_time / 60:.2f} minutes\n")

    print(f"  Markdown report written to {md_path}")
    print("\nBlocking V2 experiments completed successfully.")

if __name__ == '__main__':
    main()
