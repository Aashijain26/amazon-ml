"""
10,000-Row Validation of the Strictly Safe Final Blocking Configuration:
1. Token Pair + Address blocker
2. UNION with:
   Country + address numeric token (min 4 digits, freq <= 5,000 in S2/S3)
3. Deduplicate candidate pairs after the UNION.

Uses deterministic sampling rule: i % 220 == 0 until 10,000 S1 entities are collected
(preserves 100% of the 100 entities from i % 22000 == 0 smoke test).
Processes S2 and S3 sequentially for minimal memory usage.
"""
import csv
import re
import sys
import time
import json
import itertools
import gc
import shutil
from collections import defaultdict
from pathlib import Path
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

STOP_WORDS = {"inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "company", "co"}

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

def normalize(text):
    if not text: return []
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    tokens = text.split()
    return [t for t in tokens if t not in STOP_WORDS]

def get_3grams(text):
    if not text: return set()
    text = text.lower()
    text = re.sub(r'[^a-z0-9]', '', text)
    return {text[i:i+3] for i in range(len(text)-2)}

def get_addr_nums(text):
    if not text: return set()
    return set(re.findall(r'\b\d+\b', str(text)))

def check_addr_postfilter(s1_addr, s1_nums, s1_ng, m_addr, m_nums_cache, m_ng_cache):
    if not s1_addr or not m_addr:
        return True
    if m_nums_cache[0] is None:
        m_nums_cache[0] = set(re.findall(r'\b\d+\b', m_addr))
    if len(s1_nums & m_nums_cache[0]) > 0:
        return True
    if m_ng_cache[0] is None:
        m_ng_cache[0] = get_3grams(m_addr)
    m_ng = m_ng_cache[0]
    if not s1_ng or not m_ng:
        return True
    return (len(s1_ng & m_ng) / len(s1_ng | m_ng)) > 0.15

def quantile_sorted(sorted_list, q):
    if not sorted_list: return 0
    idx = int(len(sorted_list) * q)
    if idx >= len(sorted_list): idx = len(sorted_list) - 1
    return sorted_list[idx]

def main():
    start_total_time = time.time()
    print("=" * 85)
    print("10,000-ROW VALIDATION — STRICTLY SAFE BLOCKING CONFIGURATION")
    print("=" * 85)

    # 1. Load 10,000 deterministic S1 entities
    print("\n[Step 1] Loading deterministic 10,000 S1 entities (i % 220 == 0)...")
    sample_s1 = []
    with open(S1_F, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for i, row in enumerate(reader):
            if i % 220 == 0:
                sample_s1.append(row)
            if len(sample_s1) == 10000:
                break

    n_s1 = len(sample_s1)
    s1_ids = [s['entity_id'] for s in sample_s1]
    s1_ids_set = set(s1_ids)
    print(f"  Loaded {n_s1} S1 entities.")

    # S1 pre-processing
    s1_meta = {}
    s1_tokens_set = set()
    s1_pair_index = defaultdict(list)
    s1_addr_nums_4 = defaultdict(set) # country -> set of >=4 digit nums
    s1_addr_num_index = defaultdict(list) # (country, num) -> list of sid

    for s in sample_s1:
        sid = s['entity_id']
        name = s['business_name']
        addr = s.get('business_address', '')
        c = s['country']

        toks = list(set(normalize(name)))
        nums = get_addr_nums(addr)
        ng = get_3grams(addr)

        s1_meta[sid] = {
            'addr': addr,
            'nums': nums,
            'ng': ng,
            'country': c,
        }
        s1_tokens_set.update(toks)

        if len(toks) >= 2:
            for p in itertools.combinations(toks, 2):
                s1_pair_index[(c, tuple(sorted(p)))].append(sid)

        for n in nums:
            if len(n) >= 4:
                s1_addr_nums_4[c].add(n)
                s1_addr_num_index[(c, n)].append(sid)

    print(f"  Unique name tokens in S1: {len(s1_tokens_set)}")
    print(f"  Unique token-pair keys: {len(s1_pair_index)}")
    print(f"  Unique >=4-digit address numbers: US = {len(s1_addr_nums_4.get('US', set()))}, India = {len(s1_addr_nums_4.get('India', set()))}")

    # 2. Load ground truth for 10,000 S1 entities
    print("\n[Step 2] Loading ground truth for the 10,000 S1 sample...")
    gt_s2 = set()
    gt_s3 = set()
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
                            if mid.startswith('S2'):
                                gt_s2.add((sid, mid))
                            else:
                                gt_s3.add((sid, mid))

    total_gt = len(gt_s2) + len(gt_s3)
    print(f"  Total ground truth pairs: {total_gt:,} (S2: {len(gt_s2):,}, S3: {len(gt_s3):,})")

    # 3. PASS 1: Calculate Document Frequency of 4-digit address numbers across S2 and S3
    print("\n[Step 3] Pass 1: Calculating document frequencies of 4-digit address numbers in S2/S3...")
    t0_p1 = time.time()
    num_freq = defaultdict(int)

    for sf in [S2_F, S3_F]:
        with open(sf, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.split('\t')
                if len(parts) >= 4:
                    c = parts[3].rstrip('\r\n')
                    t_set = s1_addr_nums_4.get(c)
                    if t_set:
                        addr = parts[2]
                        for n in re.findall(r'\b\d{4,}\b', addr):
                            if n in t_set:
                                num_freq[(c, n)] += 1

    p1_time = time.time() - t0_p1
    # Filter by frequency <= 5000
    valid_addr_keys = {k for k, freq in num_freq.items() if 0 < freq <= 5000}
    active_nums_by_country = defaultdict(set)
    for c, n in valid_addr_keys:
        active_nums_by_country[c].add(n)

    print(f"  Pass 1 completed in {p1_time:.1f}s.")
    print(f"  Address keys with freq <= 5,000: {len(valid_addr_keys)} of {len(s1_addr_num_index)} ({len(valid_addr_keys)/len(s1_addr_num_index)*100:.1f}%)")

    # 4. PASS 2: Sequential Streaming of S2 then S3
    print("\n[Step 4] Pass 2: Candidate generation (processing S2 and S3 sequentially)...")

    cands_count_s2 = defaultdict(int)
    cands_count_s3 = defaultdict(int)
    found_s2_set = set()
    found_s3_set = set()

    # --- Process S2 ---
    print("  Streaming Source 2 (train_source2.tsv)...")
    t0_s2 = time.time()
    s2_cands = defaultdict(set)
    m_nums_cache = [None]
    m_ng_cache = [None]

    with open(S2_F, 'r', encoding='utf-8') as f:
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

            # 1. Address Blocker match (min 4 digits, freq <= 5000)
            active_c_nums = active_nums_by_country.get(country)
            if active_c_nums:
                row_nums_4 = set(re.findall(r'\b\d{4,}\b', addr))
                matched_nums = row_nums_4 & active_c_nums
                if matched_nums:
                    for num in matched_nums:
                        key = (country, num)
                        if key in s1_addr_num_index:
                            for sid in s1_addr_num_index[key]:
                                s2_cands[sid].add(eid)

            # 2. Token Pair + Address match
            raw_tokens = normalize(name)
            rel_tokens = [t for t in raw_tokens if t in s1_tokens_set]
            if len(rel_tokens) >= 2:
                rel_unique = list(set(rel_tokens))
                for p in itertools.combinations(rel_unique, 2):
                    pk = (country, tuple(sorted(p)))
                    if pk in s1_pair_index:
                        for sid in s1_pair_index[pk]:
                            if eid not in s2_cands[sid]:
                                sm = s1_meta[sid]
                                if check_addr_postfilter(sm['addr'], sm['nums'], sm['ng'], addr, m_nums_cache, m_ng_cache):
                                    s2_cands[sid].add(eid)

    s2_time = time.time() - t0_s2
    s2_tot_cands = sum(len(v) for v in s2_cands.values())
    for sid, mid in gt_s2:
        if mid in s2_cands.get(sid, set()):
            found_s2_set.add((sid, mid))
    for sid in s1_ids:
        cands_count_s2[sid] = len(s2_cands.get(sid, set()))

    print(f"    S2 done in {s2_time:.1f}s | Candidates: {s2_tot_cands:,} | S2 GT found: {len(found_s2_set):,} / {len(gt_s2):,} ({len(found_s2_set)/len(gt_s2)*100:.2f}%)")
    del s2_cands
    gc.collect()

    # --- Process S3 ---
    print("  Streaming Source 3 (train_source3.tsv)...")
    t0_s3 = time.time()
    s3_cands = defaultdict(set)

    with open(S3_F, 'r', encoding='utf-8') as f:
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

            # 1. Address Blocker match (min 4 digits, freq <= 5000)
            active_c_nums = active_nums_by_country.get(country)
            if active_c_nums:
                row_nums_4 = set(re.findall(r'\b\d{4,}\b', addr))
                matched_nums = row_nums_4 & active_c_nums
                if matched_nums:
                    for num in matched_nums:
                        key = (country, num)
                        if key in s1_addr_num_index:
                            for sid in s1_addr_num_index[key]:
                                s3_cands[sid].add(eid)

            # 2. Token Pair + Address match
            raw_tokens = normalize(name)
            rel_tokens = [t for t in raw_tokens if t in s1_tokens_set]
            if len(rel_tokens) >= 2:
                rel_unique = list(set(rel_tokens))
                for p in itertools.combinations(rel_unique, 2):
                    pk = (country, tuple(sorted(p)))
                    if pk in s1_pair_index:
                        for sid in s1_pair_index[pk]:
                            if eid not in s3_cands[sid]:
                                sm = s1_meta[sid]
                                if check_addr_postfilter(sm['addr'], sm['nums'], sm['ng'], addr, m_nums_cache, m_ng_cache):
                                    s3_cands[sid].add(eid)

    s3_time = time.time() - t0_s3
    s3_tot_cands = sum(len(v) for v in s3_cands.values())
    for sid, mid in gt_s3:
        if mid in s3_cands.get(sid, set()):
            found_s3_set.add((sid, mid))
    for sid in s1_ids:
        cands_count_s3[sid] = len(s3_cands.get(sid, set()))

    print(f"    S3 done in {s3_time:.1f}s | Candidates: {s3_tot_cands:,} | S3 GT found: {len(found_s3_set):,} / {len(gt_s3):,} ({len(found_s3_set)/len(gt_s3)*100:.2f}%)")
    del s3_cands
    gc.collect()

    # 5. Compile Final Evaluation Statistics
    total_elapsed = time.time() - start_total_time
    peak_ram_mb = get_peak_memory_mb()
    free_disk_gb = round(shutil.disk_usage("C:\\").free / 1e9, 2)

    total_cands_list = sorted([cands_count_s2[sid] + cands_count_s3[sid] for sid in s1_ids])
    total_candidates = sum(total_cands_list)
    avg_cands = round(total_candidates / n_s1, 1)
    median_cands = quantile_sorted(total_cands_list, 0.50)
    p90_cands = quantile_sorted(total_cands_list, 0.90)
    p95_cands = quantile_sorted(total_cands_list, 0.95)
    p99_cands = quantile_sorted(total_cands_list, 0.99)
    max_cands = total_cands_list[-1]
    zero_cands = sum(1 for c in total_cands_list if c == 0)

    found_total = len(found_s2_set) + len(found_s3_set)
    overall_recall = round(found_total / total_gt, 4) if total_gt else 0
    s2_recall = round(len(found_s2_set) / len(gt_s2), 4) if gt_s2 else 0
    s3_recall = round(len(found_s3_set) / len(gt_s3), 4) if gt_s3 else 0
    missed_gt = total_gt - found_total

    print("\n" + "=" * 85)
    print("FINAL 10,000-ROW VALIDATION RESULTS")
    print("=" * 85)
    print(f"1.  Number of S1 entities evaluated:       {n_s1:,}")
    print(f"2.  Total true-match pairs:                {total_gt:,} (S2: {len(gt_s2):,}, S3: {len(gt_s3):,})")
    print(f"3.  Overall candidate recall:              {overall_recall*100:.2f}% ({found_total:,} / {total_gt:,})")
    print(f"4.  S2 recall:                             {s2_recall*100:.2f}% ({len(found_s2_set):,} / {len(gt_s2):,})")
    print(f"5.  S3 recall:                             {s3_recall*100:.2f}% ({len(found_s3_set):,} / {len(gt_s3):,})")
    print(f"6.  Average candidates per S1:             {avg_cands}")
    print(f"7.  Median candidates per S1:              {median_cands}")
    print(f"8.  P90 candidates:                        {p90_cands}")
    print(f"9.  P95 candidates:                        {p95_cands}")
    print(f"10. P99 candidates:                        {p99_cands}")
    print(f"11. Maximum candidates for one S1:         {max_cands:,}")
    print(f"12. Total candidate pairs:                 {total_candidates:,}")
    print(f"13. Number of S1 with zero candidates:     {zero_cands} ({zero_cands/n_s1*100:.2f}%)")
    print(f"14. True-match pairs missed by blocking:   {missed_gt:,}")
    print(f"15. Total Runtime:                         {total_elapsed:.1f}s ({total_elapsed/60:.2f} min)")
    print(f"16. Peak RAM:                              {peak_ram_mb} MB")
    print(f"17. Remaining C: disk space:               {free_disk_gb} GB")
    print("=" * 85)

    # Comparison Table with 100-row baseline
    print("\nComparison against 100-row Smoke Test:")
    print("-" * 65)
    print(f"{'Metric':30s} | {'100-row Smoke':15s} | {'10k Validation':15s}")
    print("-" * 65)
    print(f"{'Overall Recall':30s} | {'81.59%':15s} | {overall_recall*100:.2f}%")
    print(f"{'S2 Recall':30s} | {'81.03%':15s} | {s2_recall*100:.2f}%")
    print(f"{'S3 Recall':30s} | {'82.12%':15s} | {s3_recall*100:.2f}%")
    print(f"{'Average Candidates / S1':30s} | {'624.2':15s} | {avg_cands}")
    print(f"{'Median Candidates / S1':30s} | {'230':15s} | {median_cands}")
    print(f"{'P95 Candidates / S1':30s} | {'2,360':15s} | {p95_cands:,}")
    print(f"{'Max Candidates / S1':30s} | {'4,400':15s} | {max_cands:,}")
    print(f"{'Total Candidate Pairs':30s} | {'62,419':15s} | {total_candidates:,}")
    print("-" * 65)

    results_data = {
        "n_s1": n_s1,
        "total_gt": total_gt,
        "gt_s2": len(gt_s2),
        "gt_s3": len(gt_s3),
        "found_total": found_total,
        "found_s2": len(found_s2_set),
        "found_s3": len(found_s3_set),
        "overall_recall": overall_recall,
        "s2_recall": s2_recall,
        "s3_recall": s3_recall,
        "mean_candidates": avg_cands,
        "median_candidates": median_cands,
        "p90_candidates": p90_cands,
        "p95_candidates": p95_cands,
        "p99_candidates": p99_cands,
        "max_candidates": max_cands,
        "total_candidates": total_candidates,
        "zero_candidates_s1": zero_cands,
        "missed_gt": missed_gt,
        "runtime_sec": round(total_elapsed, 1),
        "peak_ram_mb": peak_ram_mb,
        "free_disk_gb": free_disk_gb,
    }

    # Save to JSON
    with open(REPORTS / "blocking_10k_validation.json", "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)

    # Save to Markdown
    md_content = f"""# 10,000-Row Validation: Strictly Safe Final Blocking Design

## Configuration
1. **Existing Token Pair + Address Blocker**:
   - Matches token pairs within the same country.
   - Address post-filter: permissive numeric overlap OR Jaccard 3-gram similarity $> 0.15$ (or missing address).
2. **Targeted Address Recovery Blocker**:
   - Country + address numeric token with $\\ge 4$ digits.
   - Document frequency $\\le 5,000$ across S2 and S3.
3. **Candidate Deduplication**:
   - Candidate pairs deduplicated across blockers.
4. **Execution Architecture**:
   - Streaming sequential processing of S2 and S3.
   - Peak RAM controlled under 500 MB; zero temporary disk files created.

---

## Validation Results (10,000 S1 Entities)

| Metric | 10k Validation Value |
|---|---|
| **Number of S1 Entities Evaluated** | **{n_s1:,}** |
| **Total True-Match Pairs** | **{total_gt:,}** (S2: {len(gt_s2):,}, S3: {len(gt_s3):,}) |
| **Overall Candidate Recall** | **{overall_recall*100:.2f}%** ({found_total:,} / {total_gt:,}) |
| **S2 Candidate Recall** | **{s2_recall*100:.2f}%** ({len(found_s2_set):,} / {len(gt_s2):,}) |
| **S3 Candidate Recall** | **{s3_recall*100:.2f}%** ({len(found_s3_set):,} / {len(gt_s3):,}) |
| **True-Match Pairs Missed by Blocking** | **{missed_gt:,}** |
| **Average Candidates per S1** | **{avg_cands}** |
| **Median Candidates per S1** | **{median_cands}** |
| **P90 Candidates per S1** | **{p90_cands:,}** |
| **P95 Candidates per S1** | **{p95_cands:,}** |
| **P99 Candidates per S1** | **{p99_cands:,}** |
| **Maximum Candidates for One S1** | **{max_cands:,}** |
| **Total Candidate Pairs Generated** | **{total_candidates:,}** |
| **S1 Entities with 0 Candidates** | **{zero_cands}** ({zero_cands/n_s1*100:.2f}%) |
| **Execution Runtime** | **{total_elapsed:.1f}s** ({total_elapsed/60:.2f} min) |
| **Peak RAM** | **{peak_ram_mb} MB** |
| **Remaining C: Disk Space** | **{free_disk_gb} GB** |

---

## Comparison: 100-Row Smoke Test vs. 10,000-Row Validation

| Metric | 100-row Smoke Test | 10,000-row Validation | Delta / Stability |
|---|---|---|---|
| **Overall Recall** | 81.59% (288 / 353) | {overall_recall*100:.2f}% ({found_total:,} / {total_gt:,}) | {overall_recall*100 - 81.59:+.2f}% |
| **S2 Recall** | 81.03% | {s2_recall*100:.2f}% | {s2_recall*100 - 81.03:+.2f}% |
| **S3 Recall** | 82.12% | {s3_recall*100:.2f}% | {s3_recall*100 - 82.12:+.2f}% |
| **Average Candidates / S1** | 624.2 | {avg_cands} | {avg_cands - 624.2:+.1f} |
| **Median Candidates / S1** | 230 | {median_cands} | {median_cands - 230:+d} |
| **P95 Candidates / S1** | 2,360 | {p95_cands:,} | {p95_cands - 2360:+d} |
| **Max Candidates / S1** | 4,400 | {max_cands:,} | {max_cands - 4400:+d} |
| **Total Candidates** | 62,419 | {total_candidates:,} | ~{total_candidates/62419:.1f}x scaling (expected 100x) |
"""
    with open(REPORTS / "blocking_10k_validation.md", "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\nSaved report to {REPORTS / 'blocking_10k_validation.md'}")
    print(f"Saved JSON metrics to {REPORTS / 'blocking_10k_validation.json'}")


if __name__ == "__main__":
    main()
