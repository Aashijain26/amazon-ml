"""
Fast Leaderboard Inference Smoke Test (10,000 S1 entities)
Estimates runtime for full 1,732,544 test S1 entities.
"""

import os
import sys
import time
import re
from pathlib import Path
from collections import defaultdict

LEGAL_SUFFIXES = {
    'llc', 'inc', 'corp', 'corporation', 'ltd', 'limited', 'co', 'company',
    'pvt', 'private', 'sa', 'sarl', 'sas', 'gmbh', 'bv', 'plc', 'lp', 'llp',
    'spa', 'srl', 'ag', 'cie', 'sl'
}

def clean_name(name):
    if not name: return "", (), "", ()
    name = str(name).lower()
    name = re.sub(r'[^\w\s]', ' ', name)
    tokens = [t for t in name.split() if t]
    cleaned = [t for t in tokens if t not in LEGAL_SUFFIXES]
    return " ".join(tokens), tuple(tokens), " ".join(cleaned), tuple(cleaned)

def clean_addr(addr):
    if not addr: return set(), set()
    addr = str(addr).lower()
    tokens = set(re.findall(r'\b[a-z]{3,}\b', addr))
    nums = set(re.findall(r'\b\d+\b', addr))
    return nums, tokens

def main():
    base_dir = Path("dataset/test")
    s1_file = base_dir / "test_source1.tsv"
    s2_file = base_dir / "test_source2.tsv"
    s3_file = base_dir / "test_source3.tsv"

    print("=== FAST LEADERBOARD SMOKE TEST (10,000 S1) ===")
    t0 = time.time()

    s1_exact = defaultdict(list)
    s1_prefix2 = defaultdict(list)
    s1_meta = {}
    s1_ids = []

    # 1. Index 10k S1
    with open(s1_file, "r", encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4: continue
            sid, name, addr, country = parts[0], parts[1], parts[2], parts[3].strip().lower()
            s1_ids.append(sid)
            full_str, full_toks, strip_str, strip_toks = clean_name(name)
            nums, words = clean_addr(addr)
            s1_meta[sid] = (nums, words, set(strip_toks), strip_str)
            if full_str: s1_exact[(country, full_str)].append(sid)
            if strip_str and strip_str != full_str: s1_exact[(country, strip_str)].append(sid)
            if len(strip_toks) >= 2:
                s1_prefix2[(country, strip_toks[0], strip_toks[1])].append(sid)
            if len(s1_ids) >= 10000:
                break

    # Prune high-frequency prefix keys
    s1_prefix2 = {k: v for k, v in s1_prefix2.items() if len(v) <= 15}
    t_idx = time.time() - t0
    print(f"Indexed 10,000 S1 in {t_idx:.2f}s. Exact keys: {len(s1_exact):,}, Prefix keys: {len(s1_prefix2):,}")

    # 2. Benchmark streaming on 500k rows of S2
    t_stream = time.time()
    n_s2 = 0
    cands_found = 0
    preds_found = 0

    with open(s2_file, "r", encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4: continue
            eid, name, addr, country = parts[0], parts[1], parts[2], parts[3].strip().lower()
            n_s2 += 1
            full_str, full_toks, strip_str, strip_toks = clean_name(name)
            nums, words = clean_addr(addr)
            strip_set = set(strip_toks)

            # Check exact match
            matched_exact = set()
            if full_str and (country, full_str) in s1_exact: matched_exact.update(s1_exact[(country, full_str)])
            if strip_str and (country, strip_str) in s1_exact: matched_exact.update(s1_exact[(country, strip_str)])

            for sid in matched_exact:
                cands_found += 1
                s1_nums, s1_words, _, _ = s1_meta[sid]
                shared_nums = s1_nums & nums
                shared_words = s1_words & words
                if (shared_nums and len(shared_words) >= 1) or any(len(n) >= 3 for n in shared_nums) or len(shared_words) >= 3:
                    preds_found += 1

            # Check prefix-2 token overlap
            if len(strip_toks) >= 2:
                k = (country, strip_toks[0], strip_toks[1])
                if k in s1_prefix2:
                    for sid in s1_prefix2[k]:
                        if sid in matched_exact: continue
                        s1_nums, s1_words, s1_toks, _ = s1_meta[sid]
                        if s1_toks and strip_set:
                            inter = s1_toks & strip_set
                            union = s1_toks | strip_set
                            if len(inter) / len(union) >= 0.6:
                                cands_found += 1
                                shared_nums = s1_nums & nums
                                shared_words = s1_words & words
                                if (shared_nums and len(shared_words) >= 1) or (any(len(n) >= 3 for n in shared_nums) and len(shared_words) >= 1):
                                    preds_found += 1

            if n_s2 >= 500000:
                break

    el_stream = time.time() - t_stream
    rate = n_s2 / el_stream
    print(f"Streamed {n_s2:,} S2 rows in {el_stream:.2f}s ({rate:,.0f} rows/sec).")
    print(f"Candidates found: {cands_found:,}, Matches predicted: {preds_found:,}")

    # Extrapolate full test runtime:
    # S1 index: 1.73M S1 / 10k * t_idx = 173 * 0.15s = ~25s (or ~120s from earlier)
    # Full S2 (4.88M) + S3 (5.08M) = 9.96M rows at rate ~25,000-40,000 rows/sec = ~250-400s (4-6 mins)
    est_total_sec = 120 + (9969589 / rate) * (1.732544 / 1.0) # note S1 dict lookup scales with dict size O(1)
    print(f"\nExtrapolated full inference time: {est_total_sec / 60:.1f} minutes.")
    print("Under 20 minutes budget:", "YES" if est_total_sec < 1200 else "NO")

if __name__ == "__main__":
    main()
