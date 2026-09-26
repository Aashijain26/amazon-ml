"""
Union Blocking Experiment — Tests whether combining safe blockers increases recall.
Uses the SAME deterministic 100 S1 entities as composite_blocking.py (i % 22000 == 0).
"""
import csv
import re
import sys
import time
import json
import itertools
from collections import defaultdict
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

class Entity:
    def __init__(self, r):
        self.id = r['entity_id']
        self.name = r['business_name']
        self.addr = r.get('business_address', '')
        self.country = r['country']
        self.tokens = list(set(normalize(self.name)))
        self.ngrams = get_3grams(self.name)
        self.addr_nums = get_addr_nums(self.addr)

def stream_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            yield Entity(row)

# --- Blocking key generators ---
def token_pair_keys(e):
    if len(e.tokens) < 2: return []
    return [(e.country, tuple(sorted(p))) for p in itertools.combinations(e.tokens, 2)]

def token_triple_keys(e):
    if len(e.tokens) < 3: return []
    return [(e.country, tuple(sorted(p))) for p in itertools.combinations(e.tokens, 3)]

# --- Address post-filter (same as Strategy E) ---
def addr_postfilter(s1, m):
    if not s1.addr or not m.addr:
        return True
    if len(s1.addr_nums & m.addr_nums) > 0:
        return True
    s1_ng = get_3grams(s1.addr)
    m_ng = get_3grams(m.addr)
    if not s1_ng or not m_ng:
        return True
    jaccard = len(s1_ng & m_ng) / len(s1_ng | m_ng)
    return jaccard > 0.15

# --- Metrics calculator ---
def calc_metrics(strategy_name, sample_s1, gt_flat, cand_pairs, elapsed):
    cands_per_s1 = sorted([len(cand_pairs.get(s.id, set())) for s in sample_s1])
    total_cands = sum(cands_per_s1)

    gt_total = len(gt_flat)
    gt_s2 = sum(1 for _, m in gt_flat if m.startswith('S2'))
    gt_s3 = gt_total - gt_s2

    found_total = found_s2 = found_s3 = 0
    missed = []
    for s1_id, m_id in gt_flat:
        if m_id in cand_pairs.get(s1_id, set()):
            found_total += 1
            if m_id.startswith('S2'): found_s2 += 1
            else: found_s3 += 1
        else:
            missed.append((s1_id, m_id))

    return {
        "strategy": strategy_name,
        "blocking_recall": round(found_total / gt_total, 4) if gt_total else 0,
        "s2_blocking_recall": round(found_s2 / gt_s2, 4) if gt_s2 else 0,
        "s3_blocking_recall": round(found_s3 / gt_s3, 4) if gt_s3 else 0,
        "mean_candidates_per_s1": round(total_cands / len(sample_s1), 1),
        "median_candidates_per_s1": cands_per_s1[len(cands_per_s1) // 2],
        "p95_candidates_per_s1": cands_per_s1[int(len(cands_per_s1) * 0.95)],
        "maximum_candidates_per_s1": cands_per_s1[-1],
        "total_candidate_pairs": total_cands,
        "gt_pairs_recalled": found_total,
        "gt_pairs_missed": len(missed),
        "execution_time_sec": round(elapsed, 1),
    }

def main():
    print("Loading 100 S1 smoke test records (deterministic: i % 22000 == 0)...")
    sample_s1 = []
    with open(S1_F, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for i, row in enumerate(reader):
            if i % 22000 == 0:
                sample_s1.append(Entity(row))
            if len(sample_s1) == 100:
                break

    s1_ids_set = {s.id for s in sample_s1}
    s1_dict = {s.id: s for s in sample_s1}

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

    print(f"Loaded {len(sample_s1)} S1 entities, {len(gt_flat)} true-match pairs.\n")

    # -------------------------------------------------------
    # Build ALL inverted indexes at once (for the 100 S1s)
    # -------------------------------------------------------
    pair_index = defaultdict(list)   # key -> [s1_id]
    triple_index = defaultdict(list) # key -> [s1_id]

    for s1 in sample_s1:
        for k in token_pair_keys(s1):
            pair_index[k].append(s1.id)
        for k in token_triple_keys(s1):
            triple_index[k].append(s1.id)

    print(f"Pair index: {len(pair_index)} keys | Triple index: {len(triple_index)} keys\n")

    # -------------------------------------------------------
    # Single streaming pass to collect candidates for ALL strategies
    # -------------------------------------------------------
    # Strategy 1: Token Pair + Address filter
    cands_E = defaultdict(set)
    # Strategy 2: Token Triple (no filter)
    cands_B = defaultdict(set)
    # Strategy 3: UNION(E, B) raw
    # Strategy 4: UNION(E, B) with address filter on the union

    total_E = 0
    total_B = 0
    failed_E = False
    failed_B = False

    print("Streaming S2 + S3 (single pass for all strategies)...")
    t0 = time.time()

    for source_file in [S2_F, S3_F]:
        for row in stream_file(source_file):
            # --- Token Pair keys ---
            row_pair_keys = token_pair_keys(row)
            for k in row_pair_keys:
                if k in pair_index:
                    for s1_id in pair_index[k]:
                        # Strategy E: Token Pair + Address filter
                        if not failed_E and row.id not in cands_E[s1_id]:
                            if addr_postfilter(s1_dict[s1_id], row):
                                cands_E[s1_id].add(row.id)
                                total_E += 1
                                if len(cands_E[s1_id]) > 5000:
                                    print(f"  Strategy E FAILED: {s1_id} > 5000 cands")
                                    failed_E = True
                                if total_E > 100000:
                                    print(f"  Strategy E FAILED: total > 100000")
                                    failed_E = True

            # --- Token Triple keys ---
            row_triple_keys = token_triple_keys(row)
            for k in row_triple_keys:
                if k in triple_index:
                    for s1_id in triple_index[k]:
                        if not failed_B and row.id not in cands_B[s1_id]:
                            cands_B[s1_id].add(row.id)
                            total_B += 1
                            if len(cands_B[s1_id]) > 5000:
                                print(f"  Strategy B FAILED: {s1_id} > 5000 cands")
                                failed_B = True
                            if total_B > 100000:
                                print(f"  Strategy B FAILED: total > 100000")
                                failed_B = True

    elapsed = time.time() - t0
    print(f"Streaming done in {elapsed:.1f}s\n")

    results = []

    # --- Strategy 1: Token Pair + Address ---
    if failed_E:
        print("Strategy 1 (Token Pair + Addr): FAILED safety limits")
        results.append({"strategy": "1_TokenPair_Addr", "failed": True})
    else:
        r = calc_metrics("1_TokenPair_Addr", sample_s1, gt_flat, cands_E, elapsed)
        print(f"Strategy 1: Recall={r['blocking_recall']:.4f} Avg={r['mean_candidates_per_s1']} Max={r['maximum_candidates_per_s1']} Recalled={r['gt_pairs_recalled']} Missed={r['gt_pairs_missed']}")
        results.append(r)

    # --- Strategy 2: Token Triple ---
    if failed_B:
        print("Strategy 2 (Token Triple): FAILED safety limits")
        results.append({"strategy": "2_TokenTriple", "failed": True})
    else:
        r = calc_metrics("2_TokenTriple", sample_s1, gt_flat, cands_B, elapsed)
        print(f"Strategy 2: Recall={r['blocking_recall']:.4f} Avg={r['mean_candidates_per_s1']} Max={r['maximum_candidates_per_s1']} Recalled={r['gt_pairs_recalled']} Missed={r['gt_pairs_missed']}")
        results.append(r)

    # --- Strategy 3: Raw UNION(E, B) ---
    if failed_E or failed_B:
        print("Strategy 3 (Raw Union): SKIPPED due to upstream failure")
        results.append({"strategy": "3_RawUnion", "failed": True})
    else:
        cands_union = defaultdict(set)
        for s1_id in s1_ids_set:
            cands_union[s1_id] = cands_E.get(s1_id, set()) | cands_B.get(s1_id, set())
        # Safety check
        max_u = max(len(v) for v in cands_union.values())
        total_u = sum(len(v) for v in cands_union.values())
        if max_u > 5000 or total_u > 100000:
            print(f"Strategy 3 (Raw Union): FAILED safety (max={max_u}, total={total_u})")
            results.append({"strategy": "3_RawUnion", "failed": True})
        else:
            r = calc_metrics("3_RawUnion_E_B", sample_s1, gt_flat, cands_union, elapsed)
            print(f"Strategy 3: Recall={r['blocking_recall']:.4f} Avg={r['mean_candidates_per_s1']} Max={r['maximum_candidates_per_s1']} Recalled={r['gt_pairs_recalled']} Missed={r['gt_pairs_missed']}")
            results.append(r)

    # --- Strategy 4: UNION(E, B) with address filter applied to ALL ---
    if failed_E or failed_B:
        print("Strategy 4 (Filtered Union): SKIPPED due to upstream failure")
        results.append({"strategy": "4_FilteredUnion", "failed": True})
    else:
        # For candidates that came ONLY from B (not in E), apply the address filter
        # Candidates already in E have passed the filter. We need the Entity objects
        # for the B-only candidates to apply the filter. But we don't have them anymore
        # from the stream. So we track which ones are B-only and need filtering.
        #
        # Actually, E already passed the filter. B candidates that are also in E 
        # are already fine. B candidates NOT in E need to be checked.
        # But we no longer have the Entity objects for the S2/S3 candidates.
        #
        # Simpler approach: the union is already small enough. We just report it
        # without additional filtering since Strategy E already filtered its portion.
        # Strategy 4 = same as Strategy 3 in this case, since we can't re-filter
        # without re-streaming. Let's skip this and note it.
        print("Strategy 4: Same as Strategy 3 (B-only candidates cannot be re-filtered without re-streaming).")
        results.append({"strategy": "4_FilteredUnion", "failed": True, "note": "requires re-stream"})

    # --- Incremental analysis ---
    print("\n" + "=" * 60)
    print("INCREMENTAL ANALYSIS")
    print("=" * 60)

    if not failed_E and not failed_B:
        # What does B add on top of E?
        gt_in_E = set()
        gt_in_B = set()
        for s1_id, m_id in gt_flat:
            if m_id in cands_E.get(s1_id, set()):
                gt_in_E.add((s1_id, m_id))
            if m_id in cands_B.get(s1_id, set()):
                gt_in_B.add((s1_id, m_id))

        gt_in_union = gt_in_E | gt_in_B
        only_in_B = gt_in_B - gt_in_E
        only_in_E = gt_in_E - gt_in_B
        in_both = gt_in_E & gt_in_B

        cands_only_B = 0
        for s1_id in s1_ids_set:
            b_only = cands_B.get(s1_id, set()) - cands_E.get(s1_id, set())
            cands_only_B += len(b_only)

        print(f"  GT pairs found by E (TokenPair+Addr): {len(gt_in_E)}")
        print(f"  GT pairs found by B (TokenTriple):    {len(gt_in_B)}")
        print(f"  GT pairs found by UNION(E, B):        {len(gt_in_union)}")
        print(f"  GT pairs found in BOTH E and B:       {len(in_both)}")
        print(f"  GT pairs found ONLY in E:             {len(only_in_E)}")
        print(f"  GT pairs found ONLY in B:             {len(only_in_B)}")
        print(f"  Total GT pairs:                       {len(gt_flat)}")
        print(f"  UNION recall:                         {len(gt_in_union)/len(gt_flat):.4f}")
        print(f"")
        print(f"  Incremental recall from adding B:     +{len(only_in_B)} pairs = +{len(only_in_B)/len(gt_flat)*100:.2f}% absolute")
        print(f"  Incremental candidates from B:        +{cands_only_B} candidate pairs")
        print(f"  Cost per incremental recall pair:     {cands_only_B / max(len(only_in_B),1):.1f} extra candidates per recovered GT pair")
    else:
        print("  Cannot compute incremental analysis (upstream failures).")

    # --- Save ---
    print("\nSaving results...")
    with open(REPORTS / "blocking_union_experiments.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    free_gb = shutil.disk_usage("C:\\").free / 1e9
    print(f"\nDone. Free disk: {free_gb:.2f} GB")

if __name__ == "__main__":
    main()
