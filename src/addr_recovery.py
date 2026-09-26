"""
Targeted Address Recovery Blocker Experiment.
Uses the SAME deterministic 100 S1 entities (i % 22000 == 0).
Tests:
A. Country + address number with >= 4 digits (freq cap <= 5,000)
B. Country + address number with >= 3 digits (freq caps: 100, 500, 1000, 5000)
C. UNION(Token Pair + Address, Best Safe Address Blocker)
"""
import csv
import re
import sys
import time
import json
import itertools
from collections import defaultdict, Counter
from pathlib import Path
import shutil

csv.field_size_limit(sys.maxsize)

ROOT = Path(r"C:\Users\forli\.vscode\amazon ml challenge")
DS = ROOT / "dataset" / "train"
REPORTS = ROOT / "reports"

S1_F = str(DS / "train_source1.tsv")
S2_F = str(DS / "train_source2.tsv")
S3_F = str(DS / "train_source3.tsv")
GT_F = str(DS / "train_ground_truth.tsv")

STOP_WORDS = {"inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "company", "co"}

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

def token_pair_keys(tokens, country):
    if len(tokens) < 2: return []
    return [(country, tuple(sorted(p))) for p in itertools.combinations(tokens, 2)]

def token_triple_keys(tokens, country):
    if len(tokens) < 3: return []
    return [(country, tuple(sorted(p))) for p in itertools.combinations(tokens, 3)]

def addr_postfilter(s1_addr, s1_addr_nums, s1_ng, m_addr, m_addr_nums):
    if not s1_addr or not m_addr:
        return True
    if len(s1_addr_nums & m_addr_nums) > 0:
        return True
    m_ng = get_3grams(m_addr)
    if not s1_ng or not m_ng:
        return True
    jaccard = len(s1_ng & m_ng) / len(s1_ng | m_ng)
    return jaccard > 0.15

def calc_metrics(name, sample_s1, gt_flat, cand_pairs, elapsed, missed_81=None, missed_82=None):
    cands_per_s1 = sorted([len(cand_pairs.get(s['entity_id'], set())) for s in sample_s1])
    total_cands = sum(cands_per_s1)
    n = len(sample_s1)

    gt_total = len(gt_flat)
    gt_s2 = sum(1 for _, m in gt_flat if m.startswith('S2'))
    gt_s3 = gt_total - gt_s2
    found_total = found_s2 = found_s3 = 0
    recalled_ids = set()

    for s1_id, m_id in gt_flat:
        if m_id in cand_pairs.get(s1_id, set()):
            found_total += 1
            recalled_ids.add((s1_id, m_id))
            if m_id.startswith('S2'): found_s2 += 1
            else: found_s3 += 1

    res = {
        "strategy": name,
        "blocking_recall": round(found_total / gt_total, 4) if gt_total else 0,
        "s2_blocking_recall": round(found_s2 / gt_s2, 4) if gt_s2 else 0,
        "s3_blocking_recall": round(found_s3 / gt_s3, 4) if gt_s3 else 0,
        "gt_pairs_recalled": found_total,
        "gt_pairs_missed": gt_total - found_total,
        "mean_candidates_per_s1": round(total_cands / n, 1),
        "median_candidates_per_s1": cands_per_s1[n // 2],
        "p95_candidates_per_s1": cands_per_s1[int(n * 0.95)],
        "maximum_candidates_per_s1": cands_per_s1[-1],
        "total_candidate_pairs": total_cands,
        "execution_time_sec": round(elapsed, 1),
    }

    if missed_81 is not None:
        rec_81 = missed_81 & recalled_ids
        res["missed_81_recovered"] = len(rec_81)
        res["missed_81_remaining"] = len(missed_81) - len(rec_81)

    if missed_82 is not None:
        rec_82 = missed_82 & recalled_ids
        res["missed_82_recovered"] = len(rec_82)
        res["missed_82_remaining"] = len(missed_82) - len(rec_82)

    return res, recalled_ids


def main():
    print("=" * 80)
    print("TARGETED ADDRESS RECOVERY BLOCKER EXPERIMENT")
    print("=" * 80)

    # 1. Load the exact deterministic 100 S1 records
    print("\n[Step 1] Loading deterministic 100 S1 entities (i % 22000 == 0)...")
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
    s1_tokens_all = set()
    s1_nums_by_country = defaultdict(set)
    s1_by_num = defaultdict(list)

    for s in sample_s1:
        sid = s['entity_id']
        name = s['business_name']
        addr = s.get('business_address', '')
        c = s['country']
        tokens = list(set(normalize(name)))
        nums = get_addr_nums(addr)
        ng = get_3grams(addr)

        s1_meta[sid] = {
            'entity_id': sid,
            'name': name,
            'addr': addr,
            'country': c,
            'tokens': tokens,
            'nums': nums,
            'ng': ng,
        }
        s1_tokens_all.update(tokens)

        for n in nums:
            if len(n) >= 3:
                s1_nums_by_country[c].add(n)
                s1_by_num[(c, n)].append(sid)

    print(f"  Loaded {len(sample_s1)} S1 entities.")
    print(f"  S1 unique name tokens: {len(s1_tokens_all)}")
    print(f"  S1 unique address numbers (>=3 digits): {sum(len(v) for v in s1_nums_by_country.values())}")
    for c, nums in s1_nums_by_country.items():
        print(f"    {c}: {len(nums)} unique numbers (>=3 digits)")

    # 2. Load Ground Truth
    print("\n[Step 2] Loading ground truth for sample...")
    gt_flat = []
    with open(GT_F, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            if row['source1_entity_id'] in s1_ids_set:
                m_ids = row['matched_entity_ids']
                if m_ids and m_ids.lower() not in ['nan', 'null', 'none']:
                    for mid in m_ids.split(','):
                        mid = mid.strip()
                        if mid:
                            gt_flat.append((row['source1_entity_id'], mid))

    gt_total = len(gt_flat)
    gt_s2 = sum(1 for _, m in gt_flat if m.startswith('S2'))
    gt_s3 = gt_total - gt_s2
    print(f"  Loaded {gt_total} GT pairs ({gt_s2} S2, {gt_s3} S3).")

    # 3. PASS 1: Calculate Document Frequencies in S2 + S3
    print("\n[Step 3] Pass 1: Calculating document frequency of address numbers in S2/S3...")
    t0_p1 = time.time()
    num_freq = defaultdict(int)

    for sf in [S2_F, S3_F]:
        with open(sf, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.split('\t')
                if len(parts) >= 4:
                    country = parts[3].rstrip('\r\n')
                    t_set = s1_nums_by_country.get(country)
                    if t_set:
                        addr = parts[2]
                        for n in re.findall(r'\b\d+\b', addr):
                            if n in t_set:
                                num_freq[(country, n)] += 1

    elapsed_p1 = time.time() - t0_p1
    print(f"  Pass 1 completed in {elapsed_p1:.1f}s.")
    print(f"  Found frequencies for {len(num_freq)} unique (country, num) keys.")

    # Define Configurations
    configs = {
        "A_4digit_cap5000": {"min_digits": 4, "cap": 5000, "label": "A: Country + Num >= 4 digits (cap 5000)"},
        "B_3digit_cap100":  {"min_digits": 3, "cap": 100,  "label": "B1: Country + Num >= 3 digits (cap 100)"},
        "B_3digit_cap500":  {"min_digits": 3, "cap": 500,  "label": "B2: Country + Num >= 3 digits (cap 500)"},
        "B_3digit_cap1000": {"min_digits": 3, "cap": 1000, "label": "B3: Country + Num >= 3 digits (cap 1000)"},
        "B_3digit_cap5000": {"min_digits": 3, "cap": 5000, "label": "B4: Country + Num >= 3 digits (cap 5000)"},
    }

    # Pre-estimate candidate volume before materializing
    print("\n[Step 4] Pre-estimating candidate volume before materializing:")
    print("-" * 85)
    print(f"{'Config Name':20s} | {'Keys':5s} | {'Total Est':10s} | {'Max S1 Est':10s} | {'P95 Est':8s} | {'Safety Status'}")
    print("-" * 85)

    s1_addr_keys = {cfg: defaultdict(list) for cfg in configs}
    active_addr_nums = defaultdict(set) # country -> set of active nums

    for cfg_name, cfg in configs.items():
        s1_cands_est = []
        keys_used = set()
        for s in sample_s1:
            sid = s['entity_id']
            c = s['country']
            nums = s1_meta[sid]['nums']
            cands_est = 0
            for n in nums:
                if len(n) >= cfg['min_digits']:
                    freq = num_freq.get((c, n), 0)
                    if 0 < freq <= cfg['cap']:
                        cands_est += freq
                        keys_used.add((c, n))
                        s1_addr_keys[cfg_name][(c, n)].append(sid)
                        active_addr_nums[c].add(n)
            s1_cands_est.append(cands_est)

        s1_cands_est.sort()
        tot_est = sum(s1_cands_est)
        max_est = s1_cands_est[-1]
        p95_est = s1_cands_est[95]
        status = "PASS (Safe)" if (max_est <= 5000 and tot_est <= 100000) else "FAIL (Unsafe)"
        print(f"{cfg_name:20s} | {len(keys_used):5d} | {tot_est:10d} | {max_est:10d} | {p95_est:8d} | {status}")
    print("-" * 85)

    # Inverted index for baseline Token Pair + Address (Strategy E) and Token Triple (Strategy B)
    pair_index = defaultdict(list)
    triple_index = defaultdict(list)
    for sid, meta in s1_meta.items():
        for k in token_pair_keys(meta['tokens'], meta['country']):
            pair_index[k].append(sid)
        for k in token_triple_keys(meta['tokens'], meta['country']):
            triple_index[k].append(sid)

    print(f"\nBaseline Token Pair keys: {len(pair_index)}")
    print(f"Baseline Token Triple keys: {len(triple_index)}")

    # 4. PASS 2: Stream S2 + S3 in ONE fast pass
    print("\n[Step 5] Pass 2: Streaming S2 + S3 for candidate generation (single pass)...")
    t0_p2 = time.time()

    # Candidate dictionaries
    cands_addr = {cfg: defaultdict(set) for cfg in configs}
    cands_E = defaultdict(set)      # Baseline: Token Pair + Address
    cands_Triple = defaultdict(set) # Baseline: Token Triple

    total_addr = {cfg: 0 for cfg in configs}
    total_E = 0
    total_Triple = 0
    failed_addr = {cfg: False for cfg in configs}
    failed_E = False

    for sf in [S2_F, S3_F]:
        with open(sf, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.split('\t')
                if len(parts) < 4:
                    continue
                eid = parts[0]
                name = parts[1]
                addr = parts[2]
                country = parts[3].rstrip('\r\n')

                # --- 1. Address Blocker Evaluation ---
                active_c_nums = active_addr_nums.get(country)
                if active_c_nums:
                    row_nums = set(re.findall(r'\b\d+\b', addr))
                    row_active = row_nums & active_c_nums
                    if row_active:
                        for num in row_active:
                            key = (country, num)
                            for cfg_name, cfg in configs.items():
                                if failed_addr[cfg_name]:
                                    continue
                                if key in s1_addr_keys[cfg_name]:
                                    for sid in s1_addr_keys[cfg_name][key]:
                                        if eid not in cands_addr[cfg_name][sid]:
                                            cands_addr[cfg_name][sid].add(eid)
                                            total_addr[cfg_name] += 1
                                            if len(cands_addr[cfg_name][sid]) > 5000:
                                                print(f"  {cfg_name} FAILED: S1 {sid} > 5,000")
                                                failed_addr[cfg_name] = True
                                            if total_addr[cfg_name] > 100000:
                                                print(f"  {cfg_name} FAILED: total > 100,000")
                                                failed_addr[cfg_name] = True

                # --- 2. Token Pair + Address Evaluation ---
                # Fast pre-filtering: row tokens intersecting S1 tokens
                raw_tokens = normalize(name)
                relevant_tokens = [t for t in raw_tokens if t in s1_tokens_all]

                if len(relevant_tokens) >= 2 and not failed_E:
                    rel_unique = list(set(relevant_tokens))
                    # Token Pair
                    for p in itertools.combinations(rel_unique, 2):
                        pk = (country, tuple(sorted(p)))
                        if pk in pair_index:
                            for sid in pair_index[pk]:
                                if eid not in cands_E[sid]:
                                    s_meta = s1_meta[sid]
                                    m_addr_nums = get_addr_nums(addr)
                                    if addr_postfilter(s_meta['addr'], s_meta['nums'], s_meta['ng'], addr, m_addr_nums):
                                        cands_E[sid].add(eid)
                                        total_E += 1
                                        if len(cands_E[sid]) > 5000:
                                            print(f"  Baseline E FAILED: S1 {sid} > 5,000")
                                            failed_E = True
                                        if total_E > 100000:
                                            print(f"  Baseline E FAILED: total > 100,000")
                                            failed_E = True

                # Token Triple (for reproducing exact 81 missed pairs from Union)
                if len(relevant_tokens) >= 3:
                    rel_unique = list(set(relevant_tokens))
                    for p in itertools.combinations(rel_unique, 3):
                        tk = (country, tuple(sorted(p)))
                        if tk in triple_index:
                            for sid in triple_index[tk]:
                                cands_Triple[sid].add(eid)

    elapsed_p2 = time.time() - t0_p2
    print(f"  Pass 2 completed in {elapsed_p2:.1f}s.")

    # 5. Baseline Evaluation
    print("\n[Step 6] Evaluating Baselines...")
    baseline_E_recalled = set()
    baseline_E_missed = set()
    for sid, mid in gt_flat:
        if mid in cands_E.get(sid, set()):
            baseline_E_recalled.add((sid, mid))
        else:
            baseline_E_missed.add((sid, mid))

    # Union of E and Triple (the exact 81 missed from miss analysis)
    union_ET_recalled = set()
    union_ET_missed = set()
    for sid, mid in gt_flat:
        if mid in cands_E.get(sid, set()) or mid in cands_Triple.get(sid, set()):
            union_ET_recalled.add((sid, mid))
        else:
            union_ET_missed.add((sid, mid))

    print(f"  Baseline E (Token Pair + Addr): {len(baseline_E_recalled)}/353 recalled ({len(baseline_E_recalled)/353*100:.2f}%), {len(baseline_E_missed)} missed, {total_E:,} cands")
    print(f"  Union(E, Triple):               {len(union_ET_recalled)}/353 recalled ({len(union_ET_recalled)/353*100:.2f}%), {len(union_ET_missed)} missed")
    assert len(union_ET_missed) == 81, f"Expected 81 missed pairs from Union, got {len(union_ET_missed)}"
    print(f"  Confirmed exact 81 missed pairs matching miss analysis!")

    # 6. Evaluate Address Strategies Standalone
    print("\n" + "=" * 95)
    print("RESULTS: ADDRESS RECOVERY BLOCKERS (STANDALONE)")
    print("=" * 95)
    print(f"{'Strategy':20s} | {'Recall':7s} | {'S2 Rec':7s} | {'S3 Rec':7s} | {'Recov 81':8s} | {'Avg':6s} | {'Med':4s} | {'P95':5s} | {'Max':5s} | {'Total Cands':11s} | {'Time'}")
    print("-" * 95)

    all_results = []
    best_addr_name = None
    best_addr_recovered = -1

    for cfg_name in configs:
        if failed_addr[cfg_name]:
            print(f"{cfg_name:20s} | FAILED SAFETY LIMITS (total: {total_addr[cfg_name]})")
            all_results.append({"strategy": cfg_name, "failed": True})
            continue

        r, rec_ids = calc_metrics(cfg_name, sample_s1, gt_flat, cands_addr[cfg_name], elapsed_p2, union_ET_missed, baseline_E_missed)
        all_results.append(r)

        rec81 = r['missed_81_recovered']
        print(f"{cfg_name:20s} | {r['blocking_recall']*100:5.2f}% | {r['s2_blocking_recall']*100:5.2f}% | {r['s3_blocking_recall']*100:5.2f}% | {rec81:2d} / 81  | {r['mean_candidates_per_s1']:6.1f} | {r['median_candidates_per_s1']:4d} | {r['p95_candidates_per_s1']:5d} | {r['maximum_candidates_per_s1']:5d} | {r['total_candidate_pairs']:11,d} | {r['execution_time_sec']}s")

        if rec81 > best_addr_recovered:
            best_addr_recovered = rec81
            best_addr_name = cfg_name

    print("-" * 95)
    print(f"Best safe address-recovery blocker by recovered misses: {best_addr_name} (recovered {best_addr_recovered}/81 missed pairs)")

    # 7. Evaluate Strategy C: UNION(Token Pair + Address, Best Safe Address Blocker)
    print("\n" + "=" * 95)
    print(f"RESULTS: STRATEGY C — UNION(Token Pair + Address, Best Safe Address Blocker: {best_addr_name})")
    print("=" * 95)

    cands_C = defaultdict(set)
    for sid in s1_ids_set:
        cands_C[sid] = cands_E.get(sid, set()) | cands_addr[best_addr_name].get(sid, set())

    r_C, rec_C_ids = calc_metrics(f"UNION_E_{best_addr_name}", sample_s1, gt_flat, cands_C, elapsed_p2, union_ET_missed, baseline_E_missed)
    all_results.append(r_C)

    new_from_81 = union_ET_missed & rec_C_ids
    new_from_82 = baseline_E_missed & rec_C_ids
    remaining_81 = union_ET_missed - rec_C_ids
    remaining_total = set(gt_flat) - rec_C_ids

    print(f"Strategy C: Token Pair + Address UNION {best_addr_name}")
    print(f"  Overall Recall:          {r_C['blocking_recall']*100:.2f}% ({r_C['gt_pairs_recalled']} / 353)")
    print(f"  S2 Recall:               {r_C['s2_blocking_recall']*100:.2f}%")
    print(f"  S3 Recall:               {r_C['s3_blocking_recall']*100:.2f}%")
    print(f"  Baseline Recalled Pairs: {len(baseline_E_recalled)} (Token Pair + Addr alone)")
    print(f"  Newly Recovered Pairs:   {len(new_from_82)} (vs Token Pair + Addr baseline)")
    print(f"  From 81 Missed (Union):  {len(new_from_81)} / 81 recovered ({len(new_from_81)/81*100:.1f}%)")
    print(f"  Remaining Missed Pairs:  {len(remaining_total)} / 353 (remaining from 81: {len(remaining_81)})")
    print(f"  Average Candidates / S1: {r_C['mean_candidates_per_s1']}")
    print(f"  Median Candidates / S1:  {r_C['median_candidates_per_s1']}")
    print(f"  P95 Candidates / S1:     {r_C['p95_candidates_per_s1']}")
    print(f"  Maximum Candidates / S1: {r_C['maximum_candidates_per_s1']}")
    print(f"  Total Candidates:        {r_C['total_candidate_pairs']:,}")
    print(f"  Safety Limit:            MAX <= 5,000 ({r_C['maximum_candidates_per_s1'] <= 5000}), TOTAL <= 100,000 ({r_C['total_candidate_pairs'] <= 100000})")

    # 8. Also evaluate UNION with ALL safe address configs for full comparison
    print("\n" + "=" * 95)
    print("COMPARISON: TOKEN PAIR + ADDRESS UNION WITH EACH ADDRESS CONFIG")
    print("=" * 95)
    print(f"{'Union Strategy':26s} | {'Recall':7s} | {'S2 Rec':7s} | {'S3 Rec':7s} | {'+Recov':6s} | {'81 Rec':6s} | {'Avg':6s} | {'Med':4s} | {'P95':5s} | {'Max':5s} | {'Total Cands':11s}")
    print("-" * 95)

    for cfg_name in configs:
        if failed_addr[cfg_name]:
            continue
        cands_u = defaultdict(set)
        for sid in s1_ids_set:
            cands_u[sid] = cands_E.get(sid, set()) | cands_addr[cfg_name].get(sid, set())
        ru, rec_u_ids = calc_metrics(f"UNION_E_{cfg_name}", sample_s1, gt_flat, cands_u, elapsed_p2, union_ET_missed, baseline_E_missed)
        all_results.append(ru)
        newly_82 = len(baseline_E_missed & rec_u_ids)
        newly_81 = len(union_ET_missed & rec_u_ids)
        print(f"UNION + {cfg_name:18s} | {ru['blocking_recall']*100:5.2f}% | {ru['s2_blocking_recall']*100:5.2f}% | {ru['s3_blocking_recall']*100:5.2f}% | +{newly_82:2d}   | {newly_81:2d}/81 | {ru['mean_candidates_per_s1']:6.1f} | {ru['median_candidates_per_s1']:4d} | {ru['p95_candidates_per_s1']:5d} | {ru['maximum_candidates_per_s1']:5d} | {ru['total_candidate_pairs']:11,d}")

    print("-" * 95)

    # Save to JSON
    out_file = REPORTS / "blocking_addr_recovery.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved results to {out_file}")

    free_gb = shutil.disk_usage("C:\\").free / 1e9
    print(f"Free disk space: {free_gb:.2f} GB")


if __name__ == "__main__":
    main()
