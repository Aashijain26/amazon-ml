import os
import csv
import re
import sys
import time
import json
import itertools
from collections import defaultdict
from pathlib import Path
import shutil

# Increase field size limit for huge TSVs
csv.field_size_limit(sys.maxsize)

ROOT = Path(r"C:\Users\forli\.vscode\amazon ml challenge")
DS = ROOT / "dataset" / "train"
REPORTS = ROOT / "reports"
SRC = ROOT / "src"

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

class Entity:
    def __init__(self, r):
        self.id = r['entity_id']
        self.name = r['business_name']
        self.addr = r['business_address']
        self.country = r['country']
        self.tokens = list(set(normalize(self.name)))
        self.ngrams = get_3grams(self.name)
        self.addr_nums = get_addr_nums(self.addr)

def stream_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            yield Entity(row)

# ---------------------------------------------------------
# Candidate Generation Engine
# ---------------------------------------------------------
def evaluate_strategy(name, sample_s1, gt_flat, gen_s1_keys, gen_row_keys, post_filter=None):
    print(f"\nEvaluating: {name}")
    t0 = time.time()
    
    # 1. Build small inverted index for the 100 S1 records
    s1_index = defaultdict(list)
    s1_dict = {}
    for s1 in sample_s1:
        s1_dict[s1.id] = s1
        keys = gen_s1_keys(s1)
        for k in keys:
            s1_index[k].append(s1.id)
            
    print(f"  Indexed {len(s1_index)} unique blocking keys from {len(sample_s1)} S1 entities.")
    
    cand_pairs = defaultdict(set)
    total_cands = 0
    failed = False
    
    # 2. Stream S2 and S3
    for source_file in [S2_F, S3_F]:
        if failed: break
        for row in stream_file(source_file):
            keys = gen_row_keys(row)
            for k in keys:
                if k in s1_index:
                    for s1_id in s1_index[k]:
                        if row.id not in cand_pairs[s1_id]:
                            # apply optional post-filter (e.g. for Strategy E)
                            if post_filter and not post_filter(s1_dict[s1_id], row):
                                continue
                                
                            cand_pairs[s1_id].add(row.id)
                            total_cands += 1
                            
                            if len(cand_pairs[s1_id]) > 5000:
                                print(f"  => FAILED: S1 entity {s1_id} exceeded 5,000 candidates.")
                                failed = True
                                break
                            if total_cands > 100000:
                                print(f"  => FAILED: Total candidates exceeded 100,000 global limit.")
                                failed = True
                                break
                if failed: break
            if failed: break

    if failed:
        return {"strategy": name, "failed": True}
        
    print("  Materialization complete safely.")
    
    # 3. Calculate metrics
    cands_per_s1 = [len(cand_pairs[s.id]) for s in sample_s1]
    cands_per_s1.sort()
    
    gt_total = len(gt_flat)
    gt_s2 = sum(1 for gt in gt_flat if gt[1].startswith('S2'))
    gt_s3 = sum(1 for gt in gt_flat if gt[1].startswith('S3'))
    
    found_total = 0
    found_s2 = 0
    found_s3 = 0
    
    for s1_id, m_id in gt_flat:
        if m_id in cand_pairs[s1_id]:
            found_total += 1
            if m_id.startswith('S2'): found_s2 += 1
            else: found_s3 += 1
            
    res = {
        "strategy": name,
        "failed": False,
        "blocking_recall": round(found_total / gt_total, 4) if gt_total else 0.0,
        "s2_blocking_recall": round(found_s2 / gt_s2, 4) if gt_s2 else 0.0,
        "s3_blocking_recall": round(found_s3 / gt_s3, 4) if gt_s3 else 0.0,
        "mean_candidates_per_s1": round(sum(cands_per_s1) / len(sample_s1), 1),
        "median_candidates_per_s1": cands_per_s1[len(cands_per_s1)//2],
        "p90_candidates_per_s1": cands_per_s1[int(len(cands_per_s1)*0.9)],
        "p95_candidates_per_s1": cands_per_s1[int(len(cands_per_s1)*0.95)],
        "maximum_candidates_per_s1": cands_per_s1[-1],
        "total_candidate_pairs": total_cands,
        "execution_time_sec": round(time.time() - t0, 1),
        "gt_pairs_evaluated": gt_total
    }
    
    print(f"  => Recall: {res['blocking_recall']:.4f} | Avg Cands: {res['mean_candidates_per_s1']} | Max Cands: {res['maximum_candidates_per_s1']}")
    return res

# ---------------------------------------------------------
# Strategies
# ---------------------------------------------------------

def strat_A_keys(e):
    if len(e.tokens) < 2: return []
    return [(e.country, tuple(sorted(p))) for p in itertools.combinations(e.tokens, 2)]

def strat_B_keys(e):
    if len(e.tokens) < 3: return []
    return [(e.country, tuple(sorted(p))) for p in itertools.combinations(e.tokens, 3)]

def strat_C_keys(e):
    keys = []
    for i in range(len(e.tokens)):
        for j in range(len(e.tokens)):
            if i == j: continue
            tok1 = e.tokens[i]
            tok2 = e.tokens[j]
            prefs = set()
            if len(tok1) >= 1: prefs.add(tok1[:1])
            if len(tok1) >= 2: prefs.add(tok1[:2])
            for p in prefs:
                keys.append((e.country, tuple(sorted([p, tok2]))))
    return list(set(keys))

def strat_E_postfilter(s1, m):
    # Address similarity / numeric overlap
    if not s1.addr or not m.addr:
        return True # Keep if address missing
    
    if len(s1.addr_nums & m.addr_nums) > 0:
        return True
        
    s1_ng = get_3grams(s1.addr)
    m_ng = get_3grams(m.addr)
    if not s1_ng or not m_ng:
        return True
        
    jaccard = len(s1_ng & m_ng) / len(s1_ng | m_ng)
    return jaccard > 0.15 # permissive threshold

# ---------------------------------------------------------
# Main Execution
# ---------------------------------------------------------
def main():
    print("Loading 100 S1 smoke test records (deterministic)...")
    sample_s1 = []
    with open(S1_F, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        # Use simple deterministic skip to get 100 rows scattered
        for i, row in enumerate(reader):
            if i % 22000 == 0:
                sample_s1.append(Entity(row))
            if len(sample_s1) == 100:
                break
                
    s1_ids_set = {s.id for s in sample_s1}
    
    print("Loading ground truth for sample...")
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
                            
    print(f"Loaded {len(sample_s1)} S1 entities and {len(gt_flat)} true-match pairs.")

    results = []

    # Strategy A: Token Pair
    r = evaluate_strategy("A_Token_Pair", sample_s1, gt_flat, strat_A_keys, strat_A_keys)
    results.append(r)
    
    # Strategy B: Token Triple
    r = evaluate_strategy("B_Token_Triple", sample_s1, gt_flat, strat_B_keys, strat_B_keys)
    results.append(r)
    
    # Strategy C: Prefix + Token
    r = evaluate_strategy("C_Prefix_Token", sample_s1, gt_flat, strat_C_keys, strat_C_keys)
    results.append(r)
    
    # Strategy E: Token Pair + Address Signal
    r = evaluate_strategy("E_Token_Pair_AddrSignal", sample_s1, gt_flat, strat_A_keys, strat_A_keys, post_filter=strat_E_postfilter)
    results.append(r)
    
    # Strategy D: Name Character N-Gram Pairs (Needs frequency pre-computation)
    print("\nPreparing Strategy D_Ngram_Pairs...")
    print("  Calculating 3-gram frequencies for S1 n-grams in S2/S3...")
    s1_3grams_by_country = defaultdict(set)
    for s1 in sample_s1:
        s1_3grams_by_country[s1.country].update(s1.ngrams)
        
    freq_count = defaultdict(int)
    for source_file in [S2_F, S3_F]:
        for row in stream_file(source_file):
            if row.country in s1_3grams_by_country:
                for ng in row.ngrams:
                    if ng in s1_3grams_by_country[row.country]:
                        freq_count[(row.country, ng)] += 1
                        
    usable_ngrams = {k for k, v in freq_count.items() if v <= 50000}
    print(f"  Filtered down to {len(usable_ngrams)} usable ngrams (freq <= 50000).")
    
    def strat_D_keys(e):
        valid_ngrams = [ng for ng in e.ngrams if (e.country, ng) in usable_ngrams]
        if len(valid_ngrams) < 2: return []
        return [(e.country, tuple(sorted(p))) for p in itertools.combinations(valid_ngrams, 2)]

    r = evaluate_strategy("D_Ngram_Pairs", sample_s1, gt_flat, strat_D_keys, strat_D_keys)
    results.append(r)

    # Save Results
    print("\nSaving results...")
    with open(REPORTS / "blocking_composite_experiments.json", "w") as f:
        json.dump(results, f, indent=2)
        
    with open(REPORTS / "blocking_composite_experiments.md", "w") as f:
        f.write("# Composite Blocking Strategy Experiments (100 Rows)\n\n")
        f.write(f"**Ground truth pairs evaluated**: {len(gt_flat)}\n\n")
        f.write("| Strategy | Recall | S2 Recall | S3 Recall | Avg Cands | Median | p95 | Max | Total Cands | Status |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        
        for r in results:
            if r['failed']:
                f.write(f"| {r['strategy']} | - | - | - | - | - | - | - | - | **FAILED LIMITS** |\n")
            else:
                f.write(f"| {r['strategy']} | {r['blocking_recall']:.4f} | {r['s2_blocking_recall']:.4f} | {r['s3_blocking_recall']:.4f} | {r['mean_candidates_per_s1']:,.1f} | {r['median_candidates_per_s1']} | {r['p95_candidates_per_s1']} | {r['maximum_candidates_per_s1']} | {r['total_candidate_pairs']:,} | SAFE |\n")
                
    free_space = shutil.disk_usage("C:\\").free / 1e9
    print(f"\nExperiment complete. Free disk space: {free_space:.2f} GB")

if __name__ == "__main__":
    main()
