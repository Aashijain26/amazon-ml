"""
Blocking Miss Analysis — Analyzes the 81 GT pairs missed by UNION(TokenPair+Addr, TokenTriple).
Uses the SAME deterministic 100 S1 entities (i % 22000 == 0).
"""
import csv
import re
import sys
import time
import json
import itertools
import unicodedata
from collections import defaultdict, Counter
from pathlib import Path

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

def char_sim(a, b):
    if not a or not b: return 0.0
    a, b = a.lower(), b.lower()
    if a == b: return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0: return 0.0
    # Simple SequenceMatcher-like ratio
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b).ratio()

def is_non_latin(text):
    if not text: return False
    latin_count = 0
    non_latin_count = 0
    for ch in text:
        if ch.isalpha():
            cat = unicodedata.category(ch)
            if 'LATIN' in unicodedata.name(ch, ''):
                latin_count += 1
            else:
                non_latin_count += 1
    return non_latin_count > latin_count and non_latin_count > 2

def token_pair_keys(tokens, country):
    if len(tokens) < 2: return []
    return [(country, tuple(sorted(p))) for p in itertools.combinations(tokens, 2)]

def token_triple_keys(tokens, country):
    if len(tokens) < 3: return []
    return [(country, tuple(sorted(p))) for p in itertools.combinations(tokens, 3)]

def addr_postfilter(s1_addr, s1_addr_nums, m_addr, m_addr_nums):
    if not s1_addr or not m_addr:
        return True
    if len(s1_addr_nums & m_addr_nums) > 0:
        return True
    s1_ng = get_3grams(s1_addr)
    m_ng = get_3grams(m_addr)
    if not s1_ng or not m_ng:
        return True
    jaccard = len(s1_ng & m_ng) / len(s1_ng | m_ng)
    return jaccard > 0.15

def classify_miss(s1_name, s1_addr, s1_country, m_name, m_addr, m_country,
                  s1_tokens, m_tokens, name_sim):
    categories = []

    s1_nonlatin = is_non_latin(s1_name)
    m_nonlatin = is_non_latin(m_name)
    if s1_nonlatin or m_nonlatin:
        if s1_nonlatin != m_nonlatin:
            categories.append("cross_script_transliteration")
        else:
            categories.append("non_latin_both_sides")

    if len(s1_tokens) <= 1:
        categories.append("single_token_s1_name")
    if len(m_tokens) <= 1:
        categories.append("single_token_matched_name")

    meaningful_s1 = [t for t in s1_tokens if len(t) > 2]
    meaningful_m = [t for t in m_tokens if len(t) > 2]
    if len(meaningful_s1) <= 1:
        categories.append("only_one_meaningful_s1_token")
    if len(meaningful_m) <= 1:
        categories.append("only_one_meaningful_matched_token")

    shared = set(s1_tokens) & set(m_tokens)
    if len(shared) == 0 and name_sim < 0.3:
        categories.append("very_different_names")
    elif len(shared) == 0 and name_sim >= 0.3:
        categories.append("word_order_or_abbreviation")

    if name_sim >= 0.5 and len(shared) >= 1:
        # Names are somewhat similar but blocking failed - likely tokenization issue
        if len(s1_tokens) >= 2 and len(m_tokens) >= 2:
            categories.append("tokenization_or_subset_issue")

    # Check abbreviation patterns
    if s1_name and m_name:
        s1_lower = s1_name.lower()
        m_lower = m_name.lower()
        if any(len(t) <= 2 and t.isalpha() for t in s1_lower.split()) or \
           any(len(t) <= 2 and t.isalpha() for t in m_lower.split()):
            categories.append("name_has_abbreviation")

    # Address signals
    if not s1_addr and not m_addr:
        categories.append("both_addresses_missing")
    elif not s1_addr or not m_addr:
        categories.append("one_address_missing")
    else:
        s1_nums = get_addr_nums(s1_addr)
        m_nums = get_addr_nums(m_addr)
        if len(s1_nums & m_nums) > 0:
            categories.append("address_has_numeric_overlap")
        else:
            categories.append("address_no_numeric_overlap")

    if not categories:
        categories.append("other")

    return categories


def main():
    print("Loading 100 S1 smoke test records (deterministic: i % 22000 == 0)...")
    sample_s1 = {}
    with open(S1_F, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        count = 0
        for i, row in enumerate(reader):
            if i % 22000 == 0:
                sample_s1[row['entity_id']] = row
                count += 1
            if count == 100:
                break

    s1_ids_set = set(sample_s1.keys())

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

    print(f"Loaded {len(sample_s1)} S1 entities, {len(gt_flat)} true-match pairs.")

    # Reproduce the union blocker to identify missed pairs
    print("Reproducing union blocker to find missed pairs...")
    pair_index = defaultdict(list)
    triple_index = defaultdict(list)
    s1_meta = {}

    for s1_id, row in sample_s1.items():
        tokens = list(set(normalize(row['business_name'])))
        country = row['country']
        addr = row.get('business_address', '')
        s1_meta[s1_id] = {
            'name': row['business_name'],
            'addr': addr,
            'country': country,
            'tokens': tokens,
            'addr_nums': get_addr_nums(addr),
        }
        for k in token_pair_keys(tokens, country):
            pair_index[k].append(s1_id)
        for k in token_triple_keys(tokens, country):
            triple_index[k].append(s1_id)

    # Collect all matched entity IDs we need to look up
    all_matched_ids = {m_id for _, m_id in gt_flat}

    # Stream S2+S3 to find candidates AND collect matched entity details
    cands_E = defaultdict(set)
    cands_B = defaultdict(set)
    matched_details = {}

    print("Streaming S2 + S3...")
    t0 = time.time()
    for source_file in [S2_F, S3_F]:
        with open(source_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter='\t')
            for row in reader:
                eid = row['entity_id']
                name = row['business_name']
                addr = row.get('business_address', '')
                country = row['country']

                # Collect details for matched entities
                if eid in all_matched_ids:
                    matched_details[eid] = {
                        'name': name,
                        'addr': addr,
                        'country': country,
                        'tokens': list(set(normalize(name))),
                        'addr_nums': get_addr_nums(addr),
                    }

                tokens = list(set(normalize(name)))
                m_addr_nums = get_addr_nums(addr)

                # Token Pair + Addr
                for k in token_pair_keys(tokens, country):
                    if k in pair_index:
                        for s1_id in pair_index[k]:
                            if eid not in cands_E[s1_id]:
                                s1m = s1_meta[s1_id]
                                if addr_postfilter(s1m['addr'], s1m['addr_nums'], addr, m_addr_nums):
                                    cands_E[s1_id].add(eid)

                # Token Triple
                for k in token_triple_keys(tokens, country):
                    if k in triple_index:
                        for s1_id in triple_index[k]:
                            cands_B[s1_id].add(eid)

    print(f"Streaming done in {time.time()-t0:.1f}s")

    # Build union and find missed pairs
    recalled = set()
    missed = []
    for s1_id, m_id in gt_flat:
        union_cands = cands_E.get(s1_id, set()) | cands_B.get(s1_id, set())
        if m_id in union_cands:
            recalled.add((s1_id, m_id))
        else:
            missed.append((s1_id, m_id))

    print(f"\nRecalled: {len(recalled)} | Missed: {len(missed)} | Total: {len(gt_flat)}")
    print(f"Blocking recall: {len(recalled)/len(gt_flat):.4f}\n")

    # Analyze each missed pair
    print("=" * 70)
    print("MISSED PAIR ANALYSIS")
    print("=" * 70)

    category_counter = Counter()
    country_counter = Counter()
    source_counter = Counter()
    name_sims = []
    addr_sims = []
    non_latin_count = 0
    analysis_rows = []

    for s1_id, m_id in missed:
        s1 = s1_meta[s1_id]
        m = matched_details.get(m_id, None)

        if not m:
            analysis_rows.append({
                "s1_id": s1_id, "m_id": m_id,
                "s1_name": s1['name'], "m_name": "NOT FOUND IN S2/S3",
                "categories": ["entity_not_found_in_source"],
            })
            category_counter["entity_not_found_in_source"] += 1
            continue

        nsim = char_sim(s1['name'], m['name'])
        name_sims.append(nsim)

        asim = None
        if s1['addr'] and m['addr']:
            asim = char_sim(s1['addr'], m['addr'])
            addr_sims.append(asim)

        cats = classify_miss(
            s1['name'], s1['addr'], s1['country'],
            m['name'], m['addr'], m['country'],
            s1['tokens'], m['tokens'], nsim
        )

        source = "S2" if m_id.startswith("S2") else "S3"
        source_counter[source] += 1
        country_counter[s1['country']] += 1

        if is_non_latin(s1['name']) or is_non_latin(m['name']):
            non_latin_count += 1

        for c in cats:
            category_counter[c] += 1

        analysis_rows.append({
            "s1_id": s1_id, "m_id": m_id,
            "s1_name": s1['name'], "m_name": m['name'],
            "s1_addr": s1['addr'], "m_addr": m['addr'],
            "s1_country": s1['country'], "m_country": m['country'],
            "name_sim": round(nsim, 4),
            "addr_sim": round(asim, 4) if asim is not None else None,
            "categories": cats,
            "s1_tokens": s1['tokens'], "m_tokens": m['tokens'],
            "source": source,
        })

    # Print category counts
    print(f"\nTotal missed pairs: {len(missed)}")
    print(f"Non-Latin script involved: {non_latin_count} ({non_latin_count/max(len(missed),1)*100:.1f}%)")
    print(f"\nCategory Counts (a pair can have multiple categories):")
    for cat, cnt in category_counter.most_common():
        print(f"  {cat:45s} {cnt:4d}  ({cnt/len(missed)*100:5.1f}%)")

    print(f"\nBy Source:")
    for src, cnt in source_counter.most_common():
        print(f"  {src}: {cnt}")

    print(f"\nBy Country:")
    for c, cnt in country_counter.most_common():
        print(f"  {c}: {cnt}")

    if name_sims:
        name_sims_sorted = sorted(name_sims)
        n = len(name_sims_sorted)
        print(f"\nName Similarity Stats (missed pairs):")
        print(f"  Mean:   {sum(name_sims)/n:.4f}")
        print(f"  Median: {name_sims_sorted[n//2]:.4f}")
        print(f"  Min:    {name_sims_sorted[0]:.4f}")
        print(f"  Max:    {name_sims_sorted[-1]:.4f}")
        print(f"  p10:    {name_sims_sorted[int(n*0.1)]:.4f}")
        print(f"  p25:    {name_sims_sorted[int(n*0.25)]:.4f}")
        print(f"  p75:    {name_sims_sorted[int(n*0.75)]:.4f}")
        print(f"  p90:    {name_sims_sorted[int(n*0.9)]:.4f}")

    if addr_sims:
        addr_sims_sorted = sorted(addr_sims)
        n = len(addr_sims_sorted)
        print(f"\nAddress Similarity Stats (missed pairs with both addrs):")
        print(f"  N:      {n}")
        print(f"  Mean:   {sum(addr_sims)/n:.4f}")
        print(f"  Median: {addr_sims_sorted[n//2]:.4f}")
        print(f"  Min:    {addr_sims_sorted[0]:.4f}")
        print(f"  Max:    {addr_sims_sorted[-1]:.4f}")

    # Print example missed pairs
    print("\n" + "=" * 70)
    print("EXAMPLE MISSED PAIRS")
    print("=" * 70)
    for row in analysis_rows[:30]:
        print(f"\n  S1: {row['s1_id']}")
        print(f"    S1 Name:  {row['s1_name']}")
        print(f"    M  Name:  {row['m_name']}")
        if 's1_addr' in row:
            print(f"    S1 Addr:  {row.get('s1_addr', '')}")
            print(f"    M  Addr:  {row.get('m_addr', '')}")
        if 'name_sim' in row:
            print(f"    Name Sim: {row.get('name_sim', '')}")
        print(f"    Categories: {', '.join(row['categories'])}")

    # Suggest potential recovery blockers
    print("\n" + "=" * 70)
    print("POTENTIAL RECOVERY BLOCKERS")
    print("=" * 70)

    # 1. Single-token names: could use the single token as a block key within country
    single_tok_missed = [r for r in analysis_rows if "single_token_s1_name" in r.get("categories", []) or "only_one_meaningful_s1_token" in r.get("categories", [])]
    print(f"\n1. Single/one-meaningful-token S1 names: {len(single_tok_missed)} missed pairs")
    print("   Potential blocker: Country + single meaningful token (with freq cap)")
    # Estimate: check what tokens these would be
    for r in single_tok_missed[:5]:
        toks = r.get('s1_tokens', [])
        print(f"   Example: tokens={toks}, name='{r['s1_name']}'")

    # 2. Cross-script: could use address-only blocking
    cross_script = [r for r in analysis_rows if "cross_script_transliteration" in r.get("categories", [])]
    print(f"\n2. Cross-script/transliteration: {len(cross_script)} missed pairs")
    print("   Potential blocker: Country + address numeric tokens (for cross-script entities)")

    # 3. Very different names but same address
    addr_overlap = [r for r in analysis_rows if "address_has_numeric_overlap" in r.get("categories", [])]
    print(f"\n3. Different names but address numeric overlap: {len(addr_overlap)} missed pairs")
    print("   Potential blocker: Country + shared address numeric tokens (restricted to missed-pattern entities)")

    # Write markdown report
    print("\nWriting report...")
    with open(REPORTS / "blocking_miss_analysis.md", "w", encoding="utf-8") as f:
        f.write("# Blocking Miss Analysis\n\n")
        f.write(f"**Total GT pairs**: {len(gt_flat)}\n")
        f.write(f"**Recalled by UNION(TokenPair+Addr, TokenTriple)**: {len(recalled)}\n")
        f.write(f"**Missed**: {len(missed)}\n")
        f.write(f"**Blocking recall**: {len(recalled)/len(gt_flat):.4f}\n\n")

        f.write("## Category Breakdown\n\n")
        f.write("| Category | Count | % of Missed |\n")
        f.write("|---|---|---|\n")
        for cat, cnt in category_counter.most_common():
            f.write(f"| {cat} | {cnt} | {cnt/len(missed)*100:.1f}% |\n")

        f.write(f"\n## Non-Latin Scripts\n\n")
        f.write(f"- Missed pairs involving non-Latin: **{non_latin_count}** ({non_latin_count/max(len(missed),1)*100:.1f}%)\n\n")

        f.write("## Source Breakdown\n\n")
        for src, cnt in source_counter.most_common():
            f.write(f"- {src}: {cnt}\n")

        f.write("\n## Country Breakdown\n\n")
        for c, cnt in country_counter.most_common():
            f.write(f"- {c}: {cnt}\n")

        f.write("\n## Name Similarity Statistics (Missed Pairs)\n\n")
        if name_sims:
            name_sims_sorted = sorted(name_sims)
            n = len(name_sims_sorted)
            f.write(f"| Stat | Value |\n|---|---|\n")
            f.write(f"| Mean | {sum(name_sims)/n:.4f} |\n")
            f.write(f"| Median | {name_sims_sorted[n//2]:.4f} |\n")
            f.write(f"| Min | {name_sims_sorted[0]:.4f} |\n")
            f.write(f"| Max | {name_sims_sorted[-1]:.4f} |\n")
            f.write(f"| p10 | {name_sims_sorted[int(n*0.1)]:.4f} |\n")
            f.write(f"| p25 | {name_sims_sorted[int(n*0.25)]:.4f} |\n")
            f.write(f"| p75 | {name_sims_sorted[int(n*0.75)]:.4f} |\n")
            f.write(f"| p90 | {name_sims_sorted[int(n*0.9)]:.4f} |\n")

        f.write("\n## Address Similarity Statistics (Missed Pairs with Both Addresses)\n\n")
        if addr_sims:
            addr_sims_sorted = sorted(addr_sims)
            n = len(addr_sims_sorted)
            f.write(f"| Stat | Value |\n|---|---|\n")
            f.write(f"| N | {n} |\n")
            f.write(f"| Mean | {sum(addr_sims)/n:.4f} |\n")
            f.write(f"| Median | {addr_sims_sorted[n//2]:.4f} |\n")
            f.write(f"| Min | {addr_sims_sorted[0]:.4f} |\n")
            f.write(f"| Max | {addr_sims_sorted[-1]:.4f} |\n")

        f.write("\n## Example Missed Pairs\n\n")
        for row in analysis_rows[:30]:
            f.write(f"### {row['s1_id']} → {row['m_id']}\n")
            f.write(f"- **S1 Name**: {row['s1_name']}\n")
            f.write(f"- **Matched Name**: {row['m_name']}\n")
            if 's1_addr' in row:
                f.write(f"- **S1 Addr**: {row.get('s1_addr', '')}\n")
                f.write(f"- **M Addr**: {row.get('m_addr', '')}\n")
            if 'name_sim' in row:
                f.write(f"- **Name Sim**: {row.get('name_sim', '')}\n")
            f.write(f"- **Categories**: {', '.join(row['categories'])}\n\n")

        f.write("## Potential Recovery Blockers\n\n")
        f.write(f"1. **Single/few-token S1 names** ({len(single_tok_missed)} pairs): Use Country + single meaningful token with a strict frequency cap.\n")
        f.write(f"2. **Cross-script/transliteration** ({len(cross_script)} pairs): Use Country + address numeric tokens for entities where name scripts differ.\n")
        f.write(f"3. **Address numeric overlap** ({len(addr_overlap)} pairs): Use Country + shared address numerics (restricted scope).\n")

    print("Done. Report saved to reports/blocking_miss_analysis.md")


if __name__ == "__main__":
    main()
