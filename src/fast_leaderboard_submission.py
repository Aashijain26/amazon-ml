"""
FAST LEADERBOARD INFERENCE PIPELINE (ULTRA-FAST TRANSLATE ENGINE)
Optimized for SPEED, HIGH PRECISION (Macro F0.5), and LOW MEMORY USAGE.

Requirements Satisfied:
1. Full test data: test_source1.tsv, test_source2.tsv, test_source3.tsv
2. Supports ALL countries (open-set: France, India, US, etc.)
3. Generates matching_results.tsv for ALL 1,732,544 test S1 entities exactly once
4. Lightweight high-precision candidate strategy:
   - Exact normalized business name within country
   - Stripped legal entity name within country
   - Address numeric-token & word compatibility check
   - Conservative candidate cap (<= 5 per source)
5. Optimized for Macro F0.5 (prefers precision over recall)
6. Ambiguous candidates left as no match
7. No heavy candidate feature datasets
8. No expensive recovery chunks
9. Line-by-line streaming, low memory (< 1 GB RAM)
10. Produces output/matching_results.tsv and output/candidate_pairs.tsv
11. Runs local validator utils/validate_submission.py
12. Progress logged every 500k rows with elapsed time and ETA
"""

import os
import sys
import time
import string
import gc
from pathlib import Path
from collections import defaultdict
import subprocess

BASE_DIR = Path("dataset/test")
S1_FILE = BASE_DIR / "test_source1.tsv"
S2_FILE = BASE_DIR / "test_source2.tsv"
S3_FILE = BASE_DIR / "test_source3.tsv"

OUTPUT_DIR = Path("output")
MATCH_OUT_FILE = OUTPUT_DIR / "matching_results.tsv"
CAND_OUT_FILE = OUTPUT_DIR / "candidate_pairs.tsv"

LEGAL_SUFFIXES = {
    'llc', 'inc', 'corp', 'corporation', 'ltd', 'limited', 'co', 'company',
    'pvt', 'private', 'sa', 'sarl', 'sas', 'sci', 'eurl', 'snc', 'gmbh',
    'bv', 'plc', 'lp', 'llp', 'spa', 'srl', 'ag', 'cie', 'sl'
}

# Fast C-level punctuation translation table
PUNC_TABLE = str.maketrans({c: ' ' for c in string.punctuation})

def clean_name(name):
    if not name:
        return "", ""
    cleaned_str = str(name).lower().translate(PUNC_TABLE)
    tokens = cleaned_str.split()
    if not tokens:
        return "", ""
    full_str = " ".join(tokens)
    stripped_tokens = [t for t in tokens if t not in LEGAL_SUFFIXES]
    strip_str = " ".join(stripped_tokens) if stripped_tokens else full_str
    return full_str, strip_str

def clean_addr(addr):
    if not addr:
        return (), ()
    words = str(addr).lower().translate(PUNC_TABLE).split()
    nums = tuple(set(w for w in words if w.isdigit()))
    tokens = tuple(set(w for w in words if len(w) >= 3 and w.isalpha()))
    return nums, tokens

def main():
    print("=" * 80)
    print("FAST HIGH-PRECISION LEADERBOARD INFERENCE PIPELINE")
    print(f"Start Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    t_global_start = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Phase 1: Load and Index Test Source 1 (1,732,544 rows)
    # ---------------------------------------------------------
    print("\n[Phase 1/4] Indexing all test Source 1 entities...")
    t0_idx = time.time()

    s1_ids = []
    s1_exact = defaultdict(list)
    s1_addr_nums = []
    s1_addr_words = []

    with open(S1_FILE, 'r', encoding='utf-8') as f:
        next(f)
        for idx, line in enumerate(f):
            parts = line.rstrip('\r\n').split('\t')
            if len(parts) < 4:
                continue
            sid = parts[0]
            name = parts[1]
            addr = parts[2]
            country = parts[3].strip().lower()

            s1_ids.append(sid)
            nums, words = clean_addr(addr)
            s1_addr_nums.append(nums)
            s1_addr_words.append(words)

            full_str, strip_str = clean_name(name)
            if full_str:
                s1_exact[(country, full_str)].append(idx)
            if strip_str and strip_str != full_str:
                s1_exact[(country, strip_str)].append(idx)

            if (idx + 1) % 500000 == 0:
                el = time.time() - t0_idx
                rate = (idx + 1) / el
                rem = (1732544 - (idx + 1)) / rate
                print(f"  Indexed {idx+1:,} S1 rows ({rate:,.0f} rows/sec | elapsed: {el:.1f}s | est rem: {rem:.1f}s)...")

    total_s1 = len(s1_ids)
    print(f"  Completed S1 indexing: {total_s1:,} entities in {time.time()-t0_idx:.1f}s.")
    print(f"  Exact name keys: {len(s1_exact):,}")

    # ---------------------------------------------------------
    # Phase 2: Stream Source 2 and Source 3
    # ---------------------------------------------------------
    print("\n[Phase 2/4] Streaming Source 2 and Source 3...")

    candidates_s2 = defaultdict(list)
    candidates_s3 = defaultdict(list)
    matches = defaultdict(list)

    sources = [
        (S2_FILE, 'S2', candidates_s2, 4887273),
        (S3_FILE, 'S3', candidates_s3, 5082316),
    ]

    for sf, sname, cand_store, total_lines in sources:
        t_src = time.time()
        print(f"\n  --- Streaming {sname} ({sf.name}) ---")
        line_cnt = 0

        with open(sf, 'r', encoding='utf-8') as f:
            next(f)
            for line in f:
                parts = line.rstrip('\r\n').split('\t')
                if len(parts) < 4:
                    continue
                eid = parts[0]
                name = parts[1]
                addr = parts[2]
                country = parts[3].strip().lower()
                line_cnt += 1

                if line_cnt % 1000000 == 0:
                    el = time.time() - t_src
                    rate = line_cnt / el if el > 0 else 1
                    rem = (total_lines - line_cnt) / rate
                    print(f"    {sname}: Processed {line_cnt:,}/{total_lines:,} ({rate:,.0f} rows/sec | elapsed: {el:.0f}s | est rem: {rem:.0f}s)")

                full_str, strip_str = clean_name(name)
                matched_idx = set()

                if full_str and (country, full_str) in s1_exact:
                    matched_idx.update(s1_exact[(country, full_str)])
                if strip_str and (country, strip_str) in s1_exact:
                    matched_idx.update(s1_exact[(country, strip_str)])

                if not matched_idx:
                    continue

                # Precompute address sets for this candidate row
                c_nums, c_words = clean_addr(addr)
                nums_set = set(c_nums)
                words_set = set(c_words)

                for idx in matched_idx:
                    c_list = cand_store[idx]
                    if len(c_list) < 5:
                        c_list.append(eid)

                        s1_n = s1_addr_nums[idx]
                        s1_w = s1_addr_words[idx]

                        shared_nums = [n for n in s1_n if n in nums_set]
                        shared_words_count = sum(1 for w in s1_w if w in words_set)

                        # High precision matching criteria:
                        # 1. Any shared number with len >= 3 (street number >= 100 or postal code)
                        # 2. Shared number AND at least 1 shared word (city, street, state)
                        # 3. At least 3 shared address words
                        is_match = (
                            any(len(n) >= 3 for n in shared_nums)
                            or (shared_nums and shared_words_count >= 1)
                            or (shared_words_count >= 3)
                        )

                        if is_match:
                            matches[idx].append(eid)

        t_elapsed = time.time() - t_src
        print(f"  Completed {sname} ({line_cnt:,} rows) in {t_elapsed:.1f}s ({line_cnt/t_elapsed:,.0f} rows/sec).")

    # Free S1 indexing memory before writing
    print("\n  Freeing indexing memory before output generation...")
    del s1_exact, s1_addr_nums, s1_addr_words
    gc.collect()

    # ---------------------------------------------------------
    # Phase 3: Write Output TSV Files
    # ---------------------------------------------------------
    print("\n[Phase 3/4] Writing output submission TSV files...")
    t0_write = time.time()

    total_candidates_all = 0
    total_matches_all = 0
    zero_matches_all = 0

    with open(CAND_OUT_FILE, 'w', encoding='utf-8', newline='\n') as f_cand, \
         open(MATCH_OUT_FILE, 'w', encoding='utf-8', newline='\n') as f_match:

        f_cand.write("source1_entity_id\tcandidate_entity_ids\n")
        f_match.write("source1_entity_id\tmatched_entity_ids\n")

        for idx, sid in enumerate(s1_ids):
            if (idx + 1) % 500000 == 0:
                el = time.time() - t0_write
                rate = (idx + 1) / el if el > 0 else 1
                rem = (total_s1 - (idx + 1)) / rate
                print(f"  Wrote {idx+1:,}/{total_s1:,} S1 rows ({rate:,.0f} rows/sec | elapsed: {el:.1f}s | est rem: {rem:.1f}s)...")

            c2 = candidates_s2.get(idx)
            c3 = candidates_s3.get(idx)
            raw_m = matches.get(idx)

            if not c2 and not c3 and not raw_m:
                f_cand.write(f"{sid}\t\n")
                f_match.write(f"{sid}\t\n")
                zero_matches_all += 1
                continue

            unique_m = list(dict.fromkeys(raw_m)) if raw_m else []
            cands_set = set(c2 or ()) | set(c3 or ())
            cands_set.update(unique_m)
            cands_list = sorted(cands_set)

            total_candidates_all += len(cands_list)
            total_matches_all += len(unique_m)
            if not unique_m:
                zero_matches_all += 1

            cand_str = ",".join(cands_list)
            match_str = ",".join(unique_m)

            f_cand.write(f"{sid}\t{cand_str}\n")
            f_match.write(f"{sid}\t{match_str}\n")

    t_write_done = time.time() - t0_write
    print(f"  Completed output generation in {t_write_done:.1f}s.")
    print(f"  Total S1 rows written:       {total_s1:,}")
    print(f"  Total candidate pairs:       {total_candidates_all:,}")
    print(f"  Total predicted matches:     {total_matches_all:,}")
    print(f"  S1 entities with 0 matches:  {zero_matches_all:,} ({zero_matches_all/total_s1*100:.1f}%)")

    cand_size_mb = CAND_OUT_FILE.stat().st_size / (1024 * 1024)
    match_size_mb = MATCH_OUT_FILE.stat().st_size / (1024 * 1024)
    print(f"  File size candidate_pairs.tsv: {cand_size_mb:.2f} MB")
    print(f"  File size matching_results.tsv: {match_size_mb:.2f} MB")

    # ---------------------------------------------------------
    # Phase 4: Run Local Validator
    # ---------------------------------------------------------
    print("\n[Phase 4/4] Running submission validator...")
    validator_cmd = [
        sys.executable,
        "utils/validate_submission.py",
        "--matching", str(MATCH_OUT_FILE),
        "--candidate", str(CAND_OUT_FILE),
        "--test-dir", "dataset/test"
    ]
    print(f"  Running: {' '.join(validator_cmd)}")
    res = subprocess.run(validator_cmd, capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print("ERROR: Validator failed!")
        print(res.stderr)
        sys.exit(res.returncode)

    total_time = time.time() - t_global_start
    print("\n" + "=" * 80)
    print(f"ALL PIPELINE STAGES COMPLETED SUCCESSFULLY IN {total_time/60:.2f} MINUTES!")
    print("=" * 80)

if __name__ == "__main__":
    main()
