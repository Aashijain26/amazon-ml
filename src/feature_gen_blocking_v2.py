"""
Feature generation for Blocking V2 Hybrid Recovery (Budget=5,000) candidates.
Skips candidate generation — reads pre-exported temp_cands_v2_s2.parquet and temp_cands_v2_s3.parquet.
Produces features_blocking_v2_s2.parquet and features_blocking_v2_s3.parquet using the same
24-feature DuckDB SQL as feature_generation_10k.py.
"""
import csv
import re
import sys
import time
import os
import gc
import shutil
from collections import defaultdict
from pathlib import Path
import duckdb
import polars as pl
import ctypes
from ctypes import wintypes

csv.field_size_limit(sys.maxsize)

ROOT = Path(r"C:\Users\forli\.vscode\amazon ml challenge")
DS = ROOT / "dataset" / "train"
REPORTS = ROOT / "reports"

S1_F = str(DS / "train_source1.tsv")
S2_F = str(DS / "train_source2.tsv")
S3_F = str(DS / "train_source3.tsv")
GT_F = str(DS / "train_ground_truth.tsv")

S2_F_SQL = S2_F.replace("\\", "/")
S3_F_SQL = S3_F.replace("\\", "/")

STOP_WORDS = {"inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "company", "co"}

# Input: pre-exported blocking V2 candidate files
CANDS_V2_S2 = REPORTS / "temp_cands_v2_s2.parquet"
CANDS_V2_S3 = REPORTS / "temp_cands_v2_s3.parquet"

# Output: feature files
FEAT_V2_S2 = REPORTS / "features_blocking_v2_s2.parquet"
FEAT_V2_S3 = REPORTS / "features_blocking_v2_s3.parquet"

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
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    tokens = text.split()
    return " ".join([t for t in tokens if t not in STOP_WORDS])

def get_tokens(norm_text):
    return norm_text.split() if norm_text else []


def run_feature_extraction(source_file_sql, source_name, cands_parquet_path, out_parquet_path, con):
    """
    Phase 2 only: reads pre-exported candidate pairs from cands_parquet_path,
    joins with source TSV and S1/GT tables in DuckDB, computes the full 24-feature set,
    and writes the result to out_parquet_path.
    """
    print(f"\n--- Processing {source_name} ---")
    t0 = time.time()

    cands_sql = str(cands_parquet_path).replace("\\", "/")
    out_sql = str(out_parquet_path).replace("\\", "/")

    # Count candidates
    n_cands = con.execute(f"SELECT count(*) FROM read_parquet('{cands_sql}')").fetchone()[0]
    print(f"  Candidate pairs from {cands_parquet_path.name}: {n_cands:,}")

    feature_query = f"""
    COPY (
    WITH raw_src AS (
        SELECT 
            entity_id as cand_id,
            business_name as cand_raw_name,
            coalesce(business_address, '') as cand_raw_addr,
            country as cand_country,
            norm_text(business_name) as cand_norm_name,
            norm_text(coalesce(business_address, '')) as cand_norm_addr,
            get_tokens(business_name) as cand_name_tokens,
            get_tokens(coalesce(business_address, '')) as cand_addr_tokens,
            get_nums(coalesce(business_address, '')) as cand_addr_nums
        FROM read_csv('{source_file_sql}', delim='\\t', header=true, quote='', ignore_errors=true)
        WHERE entity_id IN (SELECT DISTINCT cand_id FROM read_parquet('{cands_sql}'))
    )
    SELECT 
        c.s1_id as source1_entity_id,
        c.cand_id as candidate_entity_id,
        CASE WHEN gt.m_id IS NOT NULL THEN 1 ELSE 0 END as label,

        -- 1. normalized_name_exact
        CASE WHEN s1.norm_name = s2.cand_norm_name AND s1.norm_name != '' THEN 1 ELSE 0 END as normalized_name_exact,
        -- 2. normalized_name_char_similarity
        round(1.0 - (levenshtein(s1.norm_name, s2.cand_norm_name)::DOUBLE / greatest(length(s1.norm_name), length(s2.cand_norm_name), 1)), 4) as normalized_name_char_similarity,
        -- 3. normalized_name_token_jaccard
        coalesce(round(len(list_intersect(s1.name_tokens, s2.cand_name_tokens))::DOUBLE / nullif(len(list_distinct(list_concat(s1.name_tokens, s2.cand_name_tokens))), 0), 4), 0.0) as normalized_name_token_jaccard,
        -- 4. normalized_name_token_overlap_count
        len(list_intersect(s1.name_tokens, s2.cand_name_tokens)) as normalized_name_token_overlap_count,
        -- 5. normalized_name_token_containment
        coalesce(round(len(list_intersect(s1.name_tokens, s2.cand_name_tokens))::DOUBLE / nullif(least(len(s1.name_tokens), len(s2.cand_name_tokens)), 0), 4), 0.0) as normalized_name_token_containment,
        -- 6. name_length_difference
        abs(length(s1.norm_name) - length(s2.cand_norm_name)) as name_length_difference,
        -- 7. name_length_ratio
        round(least(length(s1.norm_name), length(s2.cand_norm_name))::DOUBLE / greatest(length(s1.norm_name), length(s2.cand_norm_name), 1), 4) as name_length_ratio,
        -- 8. character_3gram_jaccard
        round(jaccard(s1.norm_name, s2.cand_norm_name), 4) as character_3gram_jaccard,

        -- Missing address indicators
        CASE WHEN s1.norm_addr != '' THEN 1 ELSE 0 END as s1_has_address,
        CASE WHEN s2.cand_norm_addr != '' THEN 1 ELSE 0 END as candidate_has_address,
        CASE WHEN s1.norm_addr != '' AND s2.cand_norm_addr != '' THEN 1 ELSE 0 END as both_have_address,

        -- 9. normalized_address_exact
        CASE WHEN s1.norm_addr = s2.cand_norm_addr AND s1.norm_addr != '' THEN 1 ELSE 0 END as normalized_address_exact,
        -- 10. normalized_address_char_similarity
        CASE WHEN s1.norm_addr != '' AND s2.cand_norm_addr != '' THEN
            round(1.0 - (levenshtein(s1.norm_addr, s2.cand_norm_addr)::DOUBLE / greatest(length(s1.norm_addr), length(s2.cand_norm_addr), 1)), 4)
        ELSE 0.0 END as normalized_address_char_similarity,
        -- 11. normalized_address_token_jaccard
        CASE WHEN s1.norm_addr != '' AND s2.cand_norm_addr != '' THEN
            coalesce(round(len(list_intersect(s1.addr_tokens, s2.cand_addr_tokens))::DOUBLE / nullif(len(list_distinct(list_concat(s1.addr_tokens, s2.cand_addr_tokens))), 0), 4), 0.0)
        ELSE 0.0 END as normalized_address_token_jaccard,
        -- 12. normalized_address_token_overlap_count
        CASE WHEN s1.norm_addr != '' AND s2.cand_norm_addr != '' THEN
            len(list_intersect(s1.addr_tokens, s2.cand_addr_tokens))
        ELSE 0 END as normalized_address_token_overlap_count,
        -- 13. normalized_address_token_containment
        CASE WHEN s1.norm_addr != '' AND s2.cand_norm_addr != '' THEN
            coalesce(round(len(list_intersect(s1.addr_tokens, s2.cand_addr_tokens))::DOUBLE / nullif(least(len(s1.addr_tokens), len(s2.cand_addr_tokens)), 0), 4), 0.0)
        ELSE 0.0 END as normalized_address_token_containment,
        -- 14. address_numeric_overlap
        CASE WHEN len(list_intersect(s1.addr_nums, s2.cand_addr_nums)) > 0 AND s1.norm_addr != '' AND s2.cand_norm_addr != '' THEN 1 ELSE 0 END as address_numeric_overlap,
        -- 15. address_numeric_overlap_count
        CASE WHEN s1.norm_addr != '' AND s2.cand_norm_addr != '' THEN
            len(list_intersect(s1.addr_nums, s2.cand_addr_nums))
        ELSE 0 END as address_numeric_overlap_count,
        -- 16. address_length_difference
        CASE WHEN s1.norm_addr != '' AND s2.cand_norm_addr != '' THEN
            abs(length(s1.norm_addr) - length(s2.cand_norm_addr))
        ELSE -1 END as address_length_difference,
        -- 17. address_length_ratio
        CASE WHEN s1.norm_addr != '' AND s2.cand_norm_addr != '' THEN
            round(least(length(s1.norm_addr), length(s2.cand_norm_addr))::DOUBLE / greatest(length(s1.norm_addr), length(s2.cand_norm_addr), 1), 4)
        ELSE 0.0 END as address_length_ratio,

        -- 18. country_match
        CASE WHEN s1.country = s2.cand_country THEN 1 ELSE 0 END as country_match,
        -- 19. country_pair
        s1.country || '_' || s2.cand_country as country_pair,
        -- 20. source
        '{source_name}' as source,
        -- 21. number_of_name_tokens_S1
        len(s1.name_tokens) as number_of_name_tokens_S1,
        -- 22. number_of_name_tokens_candidate
        len(s2.cand_name_tokens) as number_of_name_tokens_candidate,
        -- 23. number_of_address_tokens_S1
        len(s1.addr_tokens) as number_of_address_tokens_S1,
        -- 24. number_of_address_tokens_candidate
        len(s2.cand_addr_tokens) as number_of_address_tokens_candidate

    FROM read_parquet('{cands_sql}') c
    JOIN s1_table s1 ON c.s1_id = s1.s1_id
    JOIN raw_src s2 ON c.cand_id = s2.cand_id
    LEFT JOIN gt_table gt ON c.s1_id = gt.s1_id AND c.cand_id = gt.m_id
    ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """

    con.execute(feature_query)
    feat_time = time.time() - t0
    file_size_mb = os.path.getsize(out_parquet_path) / (1024 * 1024)
    print(f"  Feature extraction complete in {feat_time:.1f}s.")
    print(f"  Saved: {out_parquet_path} ({file_size_mb:.2f} MB)")
    return file_size_mb, feat_time


def main():
    total_start = time.time()
    print("=" * 85)
    print("BLOCKING V2 FEATURE GENERATION (Hybrid Recovery Budget=5,000)")
    print("=" * 85)

    # Verify candidate files exist
    for p in [CANDS_V2_S2, CANDS_V2_S3]:
        if not p.exists():
            print(f"ERROR: {p} not found. Run blocking_v2_experiments.py first.")
            sys.exit(1)

    # 1. Load 10,000 deterministic S1 sample
    print("\n[Step 1] Loading deterministic 10,000 S1 sample (i % 220 == 0)...")
    sample_s1 = []
    with open(S1_F, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for i, row in enumerate(reader):
            if i % 220 == 0:
                sample_s1.append(row)
            if len(sample_s1) == 10000:
                break

    n_s1 = len(sample_s1)
    s1_ids_set = set(s['entity_id'] for s in sample_s1)
    print(f"  Loaded {n_s1:,} S1 entities.")

    # S1 pre-processing for DuckDB table
    s1_rows_for_db = []
    for s in sample_s1:
        sid = s['entity_id']
        name = s['business_name']
        addr = s.get('business_address', '')
        c = s['country']
        norm_n = normalize_text(name)
        norm_a = normalize_text(addr)
        n_toks = get_tokens(norm_n)
        a_toks = get_tokens(norm_a)
        nums = list(set(re.findall(r'\b\d+\b', addr))) if addr else []
        s1_rows_for_db.append({
            "s1_id": sid,
            "norm_name": norm_n,
            "norm_addr": norm_a,
            "country": c,
            "name_tokens": n_toks,
            "addr_tokens": a_toks,
            "addr_nums": nums,
        })

    # 2. Load ground truth
    print("\n[Step 2] Loading ground truth for 10,000 S1 sample...")
    gt_rows_for_db = []
    gt_count = 0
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
                            gt_rows_for_db.append({"s1_id": sid, "m_id": mid})
                            gt_count += 1
    print(f"  Total ground truth pairs: {gt_count:,}")

    # 3. Initialize DuckDB
    print("\n[Step 3] Initializing DuckDB and registering lookup tables...")
    con = duckdb.connect(':memory:')
    con.execute("PRAGMA threads=8")
    con.execute("PRAGMA preserve_insertion_order=false")

    # Helper macros (same as feature_generation_10k.py)
    con.execute("""
    CREATE MACRO norm_text(t) AS regexp_replace(lower(coalesce(t, '')), '[^a-z0-9\\s]', ' ', 'g');
    CREATE MACRO get_tokens(t) AS list_filter(string_split(regexp_replace(norm_text(t), '\\s+', ' ', 'g'), ' '), x -> x != '' AND x NOT IN ('inc', 'incorporated', 'llc', 'ltd', 'limited', 'corp', 'corporation', 'company', 'co'));
    CREATE MACRO get_nums(t) AS regexp_extract_all(coalesce(t, ''), '\\b\\d+\\b');
    """)

    # Register S1 table and GT table
    s1_temp_p = REPORTS / "temp_s1_v2.parquet"
    gt_temp_p = REPORTS / "temp_gt_v2.parquet"
    df_s1 = pl.DataFrame(s1_rows_for_db)
    df_gt = pl.DataFrame(gt_rows_for_db)
    df_s1.write_parquet(s1_temp_p, compression="zstd")
    df_gt.write_parquet(gt_temp_p, compression="zstd")
    s1_temp_sql = str(s1_temp_p).replace("\\", "/")
    gt_temp_sql = str(gt_temp_p).replace("\\", "/")
    con.execute(f"CREATE VIEW s1_table AS SELECT * FROM read_parquet('{s1_temp_sql}')")
    con.execute(f"CREATE VIEW gt_table AS SELECT * FROM read_parquet('{gt_temp_sql}')")
    print(f"  Registered s1_table ({len(df_s1):,} rows) and gt_table ({len(df_gt):,} rows).")
    del df_s1, df_gt
    gc.collect()

    # 4. Process S2
    s2_mb, s2_time = run_feature_extraction(S2_F_SQL, "S2", CANDS_V2_S2, FEAT_V2_S2, con)

    # 5. Process S3
    s3_mb, s3_time = run_feature_extraction(S3_F_SQL, "S3", CANDS_V2_S3, FEAT_V2_S3, con)

    # 6. Summary
    print("\n[Step 6] Verification...")
    s2_rows = con.execute(f"SELECT count(*) FROM read_parquet('{str(FEAT_V2_S2).replace(chr(92), '/')}')").fetchone()[0]
    s3_rows = con.execute(f"SELECT count(*) FROM read_parquet('{str(FEAT_V2_S3).replace(chr(92), '/')}')").fetchone()[0]
    s2_pos = con.execute(f"SELECT sum(label) FROM read_parquet('{str(FEAT_V2_S2).replace(chr(92), '/')}')").fetchone()[0]
    s3_pos = con.execute(f"SELECT sum(label) FROM read_parquet('{str(FEAT_V2_S3).replace(chr(92), '/')}')").fetchone()[0]

    total_rows = s2_rows + s3_rows
    total_pos = s2_pos + s3_pos

    peak_ram = get_peak_memory_mb()
    free_disk_gb = round(shutil.disk_usage("C:\\").free / 1e9, 2)
    total_time_min = round((time.time() - total_start) / 60, 2)

    # Cleanup temp files
    for p in [s1_temp_p, gt_temp_p]:
        if p.exists():
            os.remove(p)

    print("\n" + "=" * 85)
    print("BLOCKING V2 FEATURE GENERATION COMPLETE")
    print("=" * 85)
    print(f"S2 Feature Rows:     {s2_rows:,}  (positives: {s2_pos:,})")
    print(f"S3 Feature Rows:     {s3_rows:,}  (positives: {s3_pos:,})")
    print(f"Total Feature Rows:  {total_rows:,}")
    print(f"Total Positives:     {total_pos:,}")
    print(f"S2 Parquet Size:     {s2_mb:.2f} MB")
    print(f"S3 Parquet Size:     {s3_mb:.2f} MB")
    print(f"Free Disk:           {free_disk_gb} GB")
    print(f"Peak RAM:            {peak_ram} MB")
    print(f"Total Runtime:       {total_time_min} minutes")
    print("=" * 85)


if __name__ == "__main__":
    main()
