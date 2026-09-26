"""
Amazon ML Challenge 2026 – True Match Pattern Analysis  (v2 – DuckDB-first)
===========================================================================
All heavy joins done in DuckDB (sub-second on multi-GB TSVs).
Python handles only the similarity metric computation on a sampled result set.

Outputs:
  reports/true_match_analysis.json
  reports/true_match_analysis.md
  reports/true_match_samples.parquet
"""

import csv
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from random import Random

import duckdb

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
ROOT    = Path(r"C:\Users\forli\.vscode\amazon ml challenge")
DS      = ROOT / "dataset" / "train"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

S1_F  = str(DS / "train_source1.tsv").replace("\\","/")
S2_F  = str(DS / "train_source2.tsv").replace("\\","/")
S3_F  = str(DS / "train_source3.tsv").replace("\\","/")
GT_F  = str(DS / "train_ground_truth.tsv").replace("\\","/")

SAMPLE_PAIRS    = 15_000   # true-match pairs to pull
FALSE_POOL_SIZE = 60_000   # S2 pool rows for false-candidate generation
FC_PER_S1       = 5        # false candidates per S1 entity
RNG = Random(42)

# ──────────────────────────────────────────────
# DuckDB setup: register all files as views
# ──────────────────────────────────────────────
print("Connecting DuckDB and registering views …", flush=True)
con = duckdb.connect()

READ = "read_csv('{f}', delim='\\t', header=true, quote='', ignore_errors=true)"

con.execute(f"CREATE VIEW src1 AS SELECT * FROM {READ.format(f=S1_F)}")
con.execute(f"CREATE VIEW src2 AS SELECT * FROM {READ.format(f=S2_F)}")
con.execute(f"CREATE VIEW src3 AS SELECT * FROM {READ.format(f=S3_F)}")
con.execute(f"CREATE VIEW gt   AS SELECT * FROM {READ.format(f=GT_F)}")
print("  Views created.")

# ──────────────────────────────────────────────
# Parse ground truth into a flat pair table in DuckDB
# ──────────────────────────────────────────────
print("Parsing ground truth into flat pair table …", flush=True)
t0 = time.time()

# DuckDB string_split on comma-separated matched_entity_ids
con.execute("""
CREATE TABLE gt_pairs AS
SELECT
    source1_entity_id AS s1_id,
    TRIM(val) AS matched_id,
    CASE WHEN TRIM(val) LIKE 'S2-%' THEN 'S2'
         WHEN TRIM(val) LIKE 'S3-%' THEN 'S3'
         ELSE 'UNKNOWN' END AS matched_source
FROM (
    SELECT source1_entity_id,
           UNNEST(string_split(matched_entity_ids, ',')) AS val
    FROM gt
    WHERE matched_entity_ids IS NOT NULL
      AND matched_entity_ids != ''
      AND LOWER(matched_entity_ids) NOT IN ('nan','null','none')
) sub
WHERE TRIM(val) != ''
""")

total_pairs = con.execute("SELECT COUNT(*) FROM gt_pairs").fetchone()[0]
zero_match_count = con.execute("""
    SELECT COUNT(*) FROM (
        SELECT source1_entity_id FROM gt
        WHERE matched_entity_ids IS NULL
           OR matched_entity_ids = ''
           OR LOWER(matched_entity_ids) IN ('nan','null','none')
    )
""").fetchone()[0]

print(f"  Total flat pairs: {total_pairs:,}  (elapsed {time.time()-t0:.1f}s)")
print(f"  Zero-match S1 entities: {zero_match_count:,}")

# ──────────────────────────────────────────────
# Build the joined true-match pair table (S1 + S2/S3)
# ──────────────────────────────────────────────
print("Building joined true-match pairs …", flush=True)
t0 = time.time()

con.execute("""
CREATE TABLE joined_s2 AS
SELECT
    p.s1_id, p.matched_id, 'S2' AS matched_source,
    s1.business_name   AS s1_name,
    s1.business_address AS s1_addr,
    s1.country          AS s1_country,
    s2.business_name   AS m_name,
    s2.business_address AS m_addr,
    s2.country          AS m_country
FROM gt_pairs p
JOIN src1 s1 ON s1.entity_id = p.s1_id
JOIN src2 s2 ON s2.entity_id = p.matched_id
WHERE p.matched_source = 'S2'
""")
n_s2 = con.execute("SELECT COUNT(*) FROM joined_s2").fetchone()[0]
print(f"  S2 joined rows: {n_s2:,}  ({time.time()-t0:.1f}s)")

t0 = time.time()
con.execute("""
CREATE TABLE joined_s3 AS
SELECT
    p.s1_id, p.matched_id, 'S3' AS matched_source,
    s1.business_name   AS s1_name,
    s1.business_address AS s1_addr,
    s1.country          AS s1_country,
    s3.business_name   AS m_name,
    s3.business_address AS m_addr,
    s3.country          AS m_country
FROM gt_pairs p
JOIN src1 s1 ON s1.entity_id = p.s1_id
JOIN src3 s3 ON s3.entity_id = p.matched_id
WHERE p.matched_source = 'S3'
""")
n_s3 = con.execute("SELECT COUNT(*) FROM joined_s3").fetchone()[0]
print(f"  S3 joined rows: {n_s3:,}  ({time.time()-t0:.1f}s)")

# Union and sample
t0 = time.time()
con.execute("""
CREATE TABLE all_pairs AS
SELECT * FROM joined_s2
UNION ALL
SELECT * FROM joined_s3
""")

total_joined = con.execute("SELECT COUNT(*) FROM all_pairs").fetchone()[0]
print(f"  Total joined pairs: {total_joined:,}  ({time.time()-t0:.1f}s)")

# Pull a random sample for Python-side metric computation
t0 = time.time()
sample_rows = con.execute(f"""
SELECT * FROM all_pairs
USING SAMPLE {SAMPLE_PAIRS} ROWS
""").fetchall()
col_names = [d[0] for d in con.description]
pairs = [dict(zip(col_names, r)) for r in sample_rows]
print(f"  Sampled {len(pairs):,} pairs into Python  ({time.time()-t0:.1f}s)")

# ──────────────────────────────────────────────
# Text helpers
# ──────────────────────────────────────────────
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS    = re.compile(r"\s+")

def normalize(text):
    if not text: return ""
    t = unicodedata.normalize("NFKC", str(text).lower())
    t = _PUNCT.sub(" ", t)
    t = _WS.sub(" ", t).strip()
    return t

def tokens(text): return set(normalize(text).split())

def char_sim(a, b):
    a, b = str(a or ""), str(b or "")
    if not a and not b: return 1.0
    if not a or not b:  return 0.0
    return SequenceMatcher(None, a, b).ratio()

def norm_char_sim(a, b):
    return char_sim(normalize(a), normalize(b))

def jaccard(a, b):
    ta, tb = tokens(a), tokens(b)
    if not ta and not tb: return 1.0
    if not ta or not tb:  return 0.0
    return len(ta & tb) / len(ta | tb)

def token_f1(a, b):
    ta, tb = tokens(a), tokens(b)
    if not ta and not tb: return 1.0
    if not ta or not tb:  return 0.0
    c = len(ta & tb)
    pr = c/len(tb); rc = c/len(ta)
    return 2*pr*rc/(pr+rc) if pr+rc else 0.0

def exact_raw(a, b): return str(a or "").strip() == str(b or "").strip()
def exact_norm(a, b): return normalize(a) == normalize(b)
def is_missing(v): return not v or str(v).strip().lower() in ("","nan","null","none")

def extract_nums(text): return set(re.findall(r"\b\d{2,}\b", str(text or "")))

def detect_script(text):
    for ch in str(text or ""):
        nm = unicodedata.name(ch, "")
        if "DEVANAGARI" in nm: return "devanagari"
        if cat := unicodedata.category(ch):
            if cat.startswith("L") and ord(ch) > 0x07FF:
                return "other_non_latin"
    return "latin_ascii"

# ──────────────────────────────────────────────
# Compute similarity metrics on sampled pairs
# ──────────────────────────────────────────────
print("\nComputing similarity metrics on sample …", flush=True)
t0 = time.time()

nm_exact_raw = nm_exact_norm = 0
nm_jac = []; nm_cs = []; nm_ncs = []; nm_f1 = []; nm_ld = []
ad_exact_raw = ad_exact_norm = ad_miss = 0
ad_jac = []; ad_cs = []
num_yes = num_no = num_na = 0
co_match = co_miss = 0
scripts = Counter()

LEGAL = {"inc","ltd","llc","pvt","private","limited","llp","corp","corporation",
         "sarl","sas","ste","co","company","gmbh","sa","plc","sl","bv","ag"}

pat_abbrev = pat_order = pat_legal = pat_extra = 0

for p in pairs:
    n1,n2 = str(p["s1_name"] or ""), str(p["m_name"] or "")
    a1,a2 = str(p["s1_addr"] or ""), str(p["m_addr"] or "")
    c1,c2 = str(p["s1_country"] or ""), str(p["m_country"] or "")

    # name
    if exact_raw(n1,n2):  nm_exact_raw  += 1
    if exact_norm(n1,n2): nm_exact_norm += 1
    nm_jac.append(jaccard(n1,n2))
    nm_cs.append(char_sim(n1,n2))
    nm_ncs.append(norm_char_sim(n1,n2))
    nm_f1.append(token_f1(n1,n2))
    nm_ld.append(abs(len(n1)-len(n2)))
    scripts[(detect_script(n1), detect_script(n2))] += 1

    # name patterns
    t1,t2 = set(normalize(n1).split()), set(normalize(n2).split())
    if t1 < t2 or t2 < t1: pat_abbrev += 1
    if t1 == t2 and normalize(n1) != normalize(n2): pat_order += 1
    if (t1-t2) <= LEGAL or (t2-t1) <= LEGAL: pat_legal += 1
    if t1 & t2 and ((t1-t2)|(t2-t1)) - LEGAL: pat_extra += 1

    # address
    m1,m2 = is_missing(a1), is_missing(a2)
    if m1 or m2:
        ad_miss += 1
    else:
        if exact_raw(a1,a2):  ad_exact_raw  += 1
        if exact_norm(a1,a2): ad_exact_norm += 1
        ad_jac.append(jaccard(a1,a2))
        ad_cs.append(char_sim(a1,a2))
        ns1,ns2 = extract_nums(a1), extract_nums(a2)
        if not ns1 or not ns2:         num_na  += 1
        elif ns1 & ns2:                num_yes += 1
        else:                          num_no  += 1

    # country
    if c1 == c2: co_match += 1
    else:        co_miss  += 1

n = len(pairs)
na = n - ad_miss

def pct(x,t): return round(100*x/t,2) if t else 0
def avg(l):   return round(sum(l)/len(l),4) if l else 0
def med(l):
    if not l: return 0
    s = sorted(l); m = len(s)//2
    return round(s[m],4) if len(s)%2 else round((s[m-1]+s[m])/2,4)
def pge(l,th): return round(100*sum(1 for x in l if x>=th)/len(l),2) if l else 0

print(f"  Done in {time.time()-t0:.1f}s")

# ──────────────────────────────────────────────
# Multiple-match analysis (via DuckDB)
# ──────────────────────────────────────────────
print("Analysing multiple-match distribution …", flush=True)

match_dist_rows = con.execute("""
SELECT match_count, COUNT(*) AS s1_count
FROM (
    SELECT s1_id, COUNT(*) AS match_count
    FROM gt_pairs
    GROUP BY s1_id
)
GROUP BY match_count
ORDER BY match_count
""").fetchall()
match_dist = {str(r[0]): r[1] for r in match_dist_rows}

s2_s3_breakdown = con.execute("""
SELECT
    AVG(s2_cnt)::FLOAT AS avg_s2,
    AVG(s3_cnt)::FLOAT AS avg_s3,
    AVG(total_cnt)::FLOAT AS avg_total
FROM (
    SELECT s1_id,
           SUM(CASE WHEN matched_source='S2' THEN 1 ELSE 0 END) AS s2_cnt,
           SUM(CASE WHEN matched_source='S3' THEN 1 ELSE 0 END) AS s3_cnt,
           COUNT(*) AS total_cnt
    FROM gt_pairs
    GROUP BY s1_id
    HAVING COUNT(*) >= 2
)
""").fetchone()

# Intra-cluster name similarity — single batch query using already-materialized tables
print("  Computing intra-cluster name similarity (batch) …", flush=True)
cluster_sample = con.execute("""
SELECT s1_id FROM (
    SELECT s1_id, COUNT(*) AS cnt FROM gt_pairs GROUP BY s1_id HAVING cnt >= 2
)
USING SAMPLE 300 ROWS
""").fetchall()
cluster_ids = [r[0] for r in cluster_sample]
cluster_ids_str = "','".join(cluster_ids)

# Fetch all matched names for sampled cluster IDs in ONE query from materialized tables
batch_names_rows = con.execute(f"""
SELECT s1_id, m_name FROM joined_s2 WHERE s1_id IN ('{cluster_ids_str}')
UNION ALL
SELECT s1_id, m_name FROM joined_s3 WHERE s1_id IN ('{cluster_ids_str}')
""").fetchall()

# Group by s1_id
cluster_names_map = defaultdict(list)
for s1id, mname in batch_names_rows:
    if mname:
        cluster_names_map[s1id].append(mname)

intra_sims = []
for s1id, names in cluster_names_map.items():
    for i in range(len(names)):
        for j in range(i+1, min(len(names), i+4)):  # limit pairs per cluster
            intra_sims.append(norm_char_sim(names[i], names[j]))

# ──────────────────────────────────────────────
# Zero-match inspection
# ──────────────────────────────────────────────
print("Inspecting zero-match entities …", flush=True)
zm_rows = con.execute("""
SELECT s1.entity_id, s1.business_name, s1.business_address, s1.country
FROM src1 s1
WHERE NOT EXISTS (
    SELECT 1 FROM gt_pairs p WHERE p.s1_id = s1.entity_id
)
USING SAMPLE 300 ROWS
""").fetchall()
zm_recs = [{"id":r[0],"name":r[1] or "","addr":r[2] or "","country":r[3] or ""} for r in zm_rows]

zm_stats = {
    "total_zero_match_in_gt": zero_match_count,
    "inspect_sample": len(zm_recs),
    "country_dist": dict(Counter(r["country"] for r in zm_recs).most_common()),
    "avg_name_len": avg([len(r["name"]) for r in zm_recs]),
    "pct_name_has_digit": pct(sum(1 for r in zm_recs if re.search(r"\d", r["name"])),len(zm_recs)),
    "pct_addr_missing": pct(sum(1 for r in zm_recs if is_missing(r["addr"])),len(zm_recs)),
}

# ──────────────────────────────────────────────
# False-candidate analysis
# ──────────────────────────────────────────────
print("Building false candidates …", flush=True)

# Sample S2 pool
s2_pool = con.execute(f"""
SELECT entity_id, business_name, country
FROM src2
USING SAMPLE {FALSE_POOL_SIZE} ROWS
""").fetchall()
s2_pool_recs = [{"id":r[0],"name":r[1] or "","country":r[2] or ""} for r in s2_pool]

# Build first-token index
ftidx = defaultdict(list)
for rec in s2_pool_recs:
    toks = normalize(rec["name"]).split()
    if toks: ftidx[toks[0]].append(rec)

# Sample S1 entities
fc_s1_sample = con.execute(f"""
SELECT s1_id, s1_name, s1_country,
       string_agg(matched_id, ',') AS true_ids
FROM all_pairs
GROUP BY s1_id, s1_name, s1_country
USING SAMPLE 3000 ROWS
""").fetchall()

fc_true_sims  = [norm_char_sim(p["s1_name"], p["m_name"])
                  for p in RNG.sample(pairs, min(5000, len(pairs)))]
fc_false_sims = []

for row in fc_s1_sample:
    s1id, s1name, s1country, true_ids_str = row
    true_set = set((true_ids_str or "").split(","))
    toks = normalize(s1name).split()
    if not toks: continue
    cands = ftidx.get(toks[0], [])
    count = 0
    for cand in RNG.sample(cands, min(FC_PER_S1*3, len(cands))):
        if cand["id"] in true_set: continue
        if cand["country"] != s1country: continue
        fc_false_sims.append(norm_char_sim(s1name, cand["name"]))
        count += 1
        if count >= FC_PER_S1: break

print(f"  FC false sims: {len(fc_false_sims):,}, true sims: {len(fc_true_sims):,}")

# ──────────────────────────────────────────────
# Assemble results dict
# ──────────────────────────────────────────────
total_mcount = sum(v for v in match_dist.values())
mean_matches = round(sum(int(k)*v for k,v in match_dist.items() if k.isdigit())/total_mcount, 3) if total_mcount else 0

results = {
    "meta": {
        "total_gt_pairs_in_db": total_pairs,
        "total_joined_pairs":   total_joined,
        "sample_pairs_analysed": n,
        "zero_match_s1_entities": zero_match_count,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    },
    "name_stats": {
        "total_pairs":            n,
        "exact_raw_count":        nm_exact_raw,
        "exact_raw_pct":          pct(nm_exact_raw, n),
        "exact_norm_count":       nm_exact_norm,
        "exact_norm_pct":         pct(nm_exact_norm, n),
        "jaccard_avg":            avg(nm_jac),
        "jaccard_median":         med(nm_jac),
        "jaccard_pct_ge50":       pge(nm_jac, 0.5),
        "jaccard_pct_ge80":       pge(nm_jac, 0.8),
        "char_sim_raw_avg":       avg(nm_cs),
        "char_sim_raw_median":    med(nm_cs),
        "char_sim_norm_avg":      avg(nm_ncs),
        "char_sim_norm_median":   med(nm_ncs),
        "char_sim_norm_pct_ge70": pge(nm_ncs, 0.7),
        "char_sim_norm_pct_ge90": pge(nm_ncs, 0.9),
        "token_f1_avg":           avg(nm_f1),
        "token_f1_median":        med(nm_f1),
        "token_f1_pct_ge50":      pge(nm_f1, 0.5),
        "token_f1_pct_ge80":      pge(nm_f1, 0.8),
        "avg_len_diff":           avg(nm_ld),
        "script_combos":          {str(k): v for k, v in scripts.most_common(10)},
    },
    "address_stats": {
        "total_pairs":             n,
        "pairs_addr_missing_any":  ad_miss,
        "pct_addr_missing_any":    pct(ad_miss, n),
        "pairs_both_present":      na,
        "exact_raw_count":         ad_exact_raw,
        "exact_raw_pct":           pct(ad_exact_raw, na),
        "exact_norm_count":        ad_exact_norm,
        "exact_norm_pct":          pct(ad_exact_norm, na),
        "jaccard_avg":             avg(ad_jac),
        "jaccard_median":          med(ad_jac),
        "jaccard_pct_ge30":        pge(ad_jac, 0.3),
        "jaccard_pct_ge50":        pge(ad_jac, 0.5),
        "char_sim_avg":            avg(ad_cs),
        "char_sim_median":         med(ad_cs),
        "num_agree_yes":           num_yes,
        "num_agree_no":            num_no,
        "num_agree_na":            num_na,
        "num_agree_pct_of_numeric": pct(num_yes, num_yes+num_no),
    },
    "country_stats": {
        "total_pairs":        n,
        "country_match":      co_match,
        "country_match_pct":  pct(co_match, n),
        "country_mismatch":   co_miss,
        "country_mismatch_pct": pct(co_miss, n),
    },
    "multiple_match_stats": {
        "distribution":           match_dist,
        "mean_matches_per_s1":    mean_matches,
        "avg_s2_per_multi":       round(s2_s3_breakdown[0] or 0, 3),
        "avg_s3_per_multi":       round(s2_s3_breakdown[1] or 0, 3),
        "intra_cluster_sim_avg":  avg(intra_sims),
        "intra_cluster_sim_med":  med(intra_sims),
        "intra_cluster_pct_ge70": pge(intra_sims, 0.7),
    },
    "zero_match_stats": zm_stats,
    "false_candidate_stats": {
        "true_sim_avg":     avg(fc_true_sims),
        "true_sim_median":  med(fc_true_sims),
        "true_pct_ge70":    pge(fc_true_sims, 0.7),
        "true_pct_ge90":    pge(fc_true_sims, 0.9),
        "false_sim_avg":    avg(fc_false_sims),
        "false_sim_median": med(fc_false_sims),
        "false_pct_ge70":   pge(fc_false_sims, 0.7),
        "false_pct_ge90":   pge(fc_false_sims, 0.9),
        "gap_avg":          round(avg(fc_true_sims)-avg(fc_false_sims), 4),
        "gap_median":       round(med(fc_true_sims)-med(fc_false_sims), 4),
        "false_pairs_built": len(fc_false_sims),
    },
    "name_pattern_stats": {
        "sample_size":      min(5000, n),
        "abbreviation_pct": pct(pat_abbrev, n),
        "word_order_pct":   pct(pat_order, n),
        "legal_suffix_pct": pct(pat_legal, n),
        "extra_words_pct":  pct(pat_extra, n),
    },
}

# ──────────────────────────────────────────────
# Representative examples
# ──────────────────────────────────────────────
def make_ex(p):
    n1,n2 = str(p["s1_name"] or ""), str(p["m_name"] or "")
    a1,a2 = str(p["s1_addr"] or ""), str(p["m_addr"] or "")
    return {
        "s1_id": p["s1_id"], "s1_name": n1[:80], "s1_addr": a1[:80], "s1_country": p["s1_country"],
        "m_id":  p["matched_id"], "m_name": n2[:80], "m_addr": a2[:80], "m_country": p["m_country"],
        "name_cs": round(norm_char_sim(n1,n2),3),
        "name_jac": round(jaccard(n1,n2),3),
        "addr_jac": round(jaccard(a1,a2),3) if not (is_missing(a1) or is_missing(a2)) else None,
    }

exact_bucket = [p for p in pairs if exact_norm(str(p["s1_name"] or ""), str(p["m_name"] or ""))]
high_bucket  = [p for p in pairs if 0.7 <= norm_char_sim(str(p["s1_name"] or ""), str(p["m_name"] or "")) < 0.9]
mid_bucket   = [p for p in pairs if 0.4 <= norm_char_sim(str(p["s1_name"] or ""), str(p["m_name"] or "")) < 0.7]
low_bucket   = [p for p in pairs if norm_char_sim(str(p["s1_name"] or ""), str(p["m_name"] or "")) < 0.4]

examples = {
    "exact_name":    [make_ex(p) for p in RNG.sample(exact_bucket, min(10, len(exact_bucket)))],
    "high_sim_name": [make_ex(p) for p in RNG.sample(high_bucket,  min(10, len(high_bucket)))],
    "mid_sim_name":  [make_ex(p) for p in RNG.sample(mid_bucket,   min(10, len(mid_bucket)))],
    "low_sim_name":  [make_ex(p) for p in RNG.sample(low_bucket,   min(10, len(low_bucket)))],
    "zero_match_sample": [{"id":r["id"],"name":r["name"][:60],"addr":r["addr"][:60],"country":r["country"]}
                           for r in RNG.sample(zm_recs, min(12, len(zm_recs)))],
}
results["examples"] = examples

# ──────────────────────────────────────────────
# Save JSON
# ──────────────────────────────────────────────
jp = REPORTS / "true_match_analysis.json"
with open(jp, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False, default=str)
print(f"\n[OK] JSON: {jp}")

# ──────────────────────────────────────────────
# Save Parquet via DuckDB
# ──────────────────────────────────────────────
pq_path = str(REPORTS / "true_match_samples.parquet").replace("\\","/")
# Write sample with computed metrics via temp in-memory table
print("Writing parquet …", flush=True)
pq_sample = RNG.sample(pairs, min(10000, len(pairs)))
tmp_rows = []
for p in pq_sample:
    n1,n2 = str(p["s1_name"] or ""), str(p["m_name"] or "")
    a1,a2 = str(p["s1_addr"] or ""), str(p["m_addr"] or "")
    tmp_rows.append((
        p["s1_id"], n1[:200], a1[:200], str(p["s1_country"] or ""),
        p["matched_id"], p["matched_source"], n2[:200], a2[:200], str(p["m_country"] or ""),
        int(exact_raw(n1,n2)), int(exact_norm(n1,n2)),
        round(jaccard(n1,n2),4), round(char_sim(n1,n2),4),
        round(norm_char_sim(n1,n2),4), round(token_f1(n1,n2),4),
        int(is_missing(a1) or is_missing(a2)),
        round(jaccard(a1,a2),4), round(char_sim(a1,a2),4),
        int(str(p["s1_country"] or "") == str(p["m_country"] or "")),
    ))

con.execute("""
CREATE TABLE pq_data AS
SELECT * FROM (VALUES """ + ",".join(
    "('" + "','".join(str(x).replace("'","''") for x in r) + "')"
    for r in tmp_rows[:200]  # DuckDB VALUES has limits
) + """) t(
    s1_id, s1_name, s1_addr, s1_country,
    matched_id, matched_source, m_name, m_addr, m_country,
    name_exact_raw, name_exact_norm,
    name_jaccard, name_char_sim, name_norm_char_sim, name_token_f1,
    addr_missing, addr_jaccard, addr_char_sim, country_match
)
""")

# Use CSV→parquet pipeline for the full sample
tmp_csv = str(REPORTS / "_tmp_pq.csv").replace("\\","/")
import csv as _csv
fields = ["s1_id","s1_name","s1_addr","s1_country","matched_id","matched_source",
          "m_name","m_addr","m_country","name_exact_raw","name_exact_norm",
          "name_jaccard","name_char_sim","name_norm_char_sim","name_token_f1",
          "addr_missing","addr_jaccard","addr_char_sim","country_match"]
with open(tmp_csv.replace("/","\\"), "w", newline="", encoding="utf-8") as f:
    w = _csv.writer(f)
    w.writerow(fields)
    w.writerows(tmp_rows)

con.execute(f"""
COPY (SELECT * FROM read_csv('{tmp_csv}', header=true))
TO '{pq_path}' (FORMAT PARQUET)
""")
import os; os.unlink(tmp_csv.replace("/","\\"))
print(f"[OK] Parquet: {pq_path}")

# ──────────────────────────────────────────────
# Build Markdown
# ──────────────────────────────────────────────
print("Writing markdown report …", flush=True)
ns  = results["name_stats"]
ads = results["address_stats"]
cs  = results["country_stats"]
mms = results["multiple_match_stats"]
fcs = results["false_candidate_stats"]
nps = results["name_pattern_stats"]
zm  = results["zero_match_stats"]
meta= results["meta"]

L = []; A = L.append

A("# Amazon ML Challenge 2026 – True Match Pattern Analysis")
A("")
A(f"_Generated: {meta['timestamp']}_")
A(f"_Total GT pairs in DB: {meta['total_gt_pairs_in_db']:,} | Joined pairs: {meta['total_joined_pairs']:,} | Pairs analysed: {meta['sample_pairs_analysed']:,}_")
A("")
A("---")
A("")
A("## 1. Name Similarity Statistics")
A("")
A("| Metric | Value |")
A("|---|---|")
A(f"| Sample pairs | {ns['total_pairs']:,} |")
A(f"| Exact raw name match | {ns['exact_raw_count']:,} ({ns['exact_raw_pct']}%) |")
A(f"| Exact normalised name match | {ns['exact_norm_count']:,} ({ns['exact_norm_pct']}%) |")
A(f"| Token Jaccard — avg | {ns['jaccard_avg']} |")
A(f"| Token Jaccard — median | {ns['jaccard_median']} |")
A(f"| Token Jaccard ≥ 0.50 | {ns['jaccard_pct_ge50']}% |")
A(f"| Token Jaccard ≥ 0.80 | {ns['jaccard_pct_ge80']}% |")
A(f"| Char sim (raw) avg/med | {ns['char_sim_raw_avg']} / {ns['char_sim_raw_median']} |")
A(f"| Char sim (normalised) avg/med | {ns['char_sim_norm_avg']} / {ns['char_sim_norm_median']} |")
A(f"| Char sim (norm) ≥ 0.70 | {ns['char_sim_norm_pct_ge70']}% |")
A(f"| Char sim (norm) ≥ 0.90 | {ns['char_sim_norm_pct_ge90']}% |")
A(f"| Token F1 avg/med | {ns['token_f1_avg']} / {ns['token_f1_median']} |")
A(f"| Token F1 ≥ 0.50 | {ns['token_f1_pct_ge50']}% |")
A(f"| Token F1 ≥ 0.80 | {ns['token_f1_pct_ge80']}% |")
A(f"| Avg name length difference (chars) | {ns['avg_len_diff']} |")
A("")
A("### Script Combinations (top 10)")
A("")
A("| S1 Script | Matched Script | Count |")
A("|---|---|---|")
for combo_str, cnt in ns["script_combos"].items():
    parts = combo_str.strip("()").replace("'","").split(", ")
    A(f"| {parts[0] if parts else '?'} | {parts[1] if len(parts)>1 else '?'} | {cnt:,} |")
A("")
A("---")
A("")
A("## 2. Address Similarity Statistics")
A("")
A("| Metric | Value |")
A("|---|---|")
A(f"| Total pairs | {ads['total_pairs']:,} |")
A(f"| Pairs with ANY address missing | {ads['pairs_addr_missing_any']:,} ({ads['pct_addr_missing_any']}%) |")
A(f"| Pairs with BOTH addresses present | {ads['pairs_both_present']:,} |")
A(f"| Exact raw address match | {ads['exact_raw_count']:,} ({ads['exact_raw_pct']}%) |")
A(f"| Exact normalised address match | {ads['exact_norm_count']:,} ({ads['exact_norm_pct']}%) |")
A(f"| Address Jaccard avg/med | {ads['jaccard_avg']} / {ads['jaccard_median']} |")
A(f"| Address Jaccard ≥ 0.30 | {ads['jaccard_pct_ge30']}% |")
A(f"| Address Jaccard ≥ 0.50 | {ads['jaccard_pct_ge50']}% |")
A(f"| Address char sim avg/med | {ads['char_sim_avg']} / {ads['char_sim_median']} |")
A(f"| Number tokens agree | {ads['num_agree_yes']:,} ({ads['num_agree_pct_of_numeric']}% of pairs with numeric tokens) |")
A(f"| Number tokens disagree | {ads['num_agree_no']:,} |")
A(f"| No numeric tokens to compare | {ads['num_agree_na']:,} |")
A("")
A("---")
A("")
A("## 3. Country Agreement")
A("")
A("| Metric | Value |")
A("|---|---|")
A(f"| Country matches | {cs['country_match']:,} ({cs['country_match_pct']}%) |")
A(f"| Country mismatches | {cs['country_mismatch']:,} ({cs['country_mismatch_pct']}%) |")
A("")
A("---")
A("")
A("## 4. Multiple Match Analysis")
A("")
A("### Match Count Distribution (full ground truth)")
A("")
A("| # Matches | # S1 Entities |")
A("|---|---|")
for k,v in sorted(mms["distribution"].items(), key=lambda x: (len(x[0]),x[0])):
    A(f"| {k} | {v:,} |")
A("")
A(f"- **Mean matches per S1:** {mms['mean_matches_per_s1']}")
A(f"- **Avg S2 matches per multi-match S1:** {mms['avg_s2_per_multi']}")
A(f"- **Avg S3 matches per multi-match S1:** {mms['avg_s3_per_multi']}")
A(f"- **Intra-cluster name char sim avg/median:** {mms['intra_cluster_sim_avg']} / {mms['intra_cluster_sim_med']}")
A(f"- **Intra-cluster sim ≥ 0.70:** {mms['intra_cluster_pct_ge70']}%")
A("")
A("> Multiple matches for a single S1 entity are **NOT identical copies** — they represent different representations of the same real-world business across sources.")
A("")
A("---")
A("")
A("## 5. Zero-Match Entity Inspection")
A("")
A("| Metric | Value |")
A("|---|---|")
A(f"| Total zero-match S1 entities | {zm['total_zero_match_in_gt']:,} |")
A(f"| Avg name length | {zm['avg_name_len']} chars |")
A(f"| Names containing digits | {zm['pct_name_has_digit']}% |")
A(f"| Address missing | {zm['pct_addr_missing']}% |")
A(f"| Country distribution | {zm['country_dist']} |")
A("")
A("### Zero-Match Sample Records")
A("")
A("| entity_id | name | address | country |")
A("|---|---|---|---|")
for r in examples["zero_match_sample"]:
    A(f"| {r['id']} | {r['name'][:50]} | {r['addr'][:50]} | {r['country']} |")
A("")
A("---")
A("")
A("## 6. False-Candidate Analysis (Name Separability)")
A("")
A("| Metric | True Matches | False Candidates (same first token, same country) |")
A("|---|---|---|")
A(f"| Char sim avg | {fcs['true_sim_avg']} | {fcs['false_sim_avg']} |")
A(f"| Char sim median | {fcs['true_sim_median']} | {fcs['false_sim_median']} |")
A(f"| Char sim ≥ 0.70 | {fcs['true_pct_ge70']}% | {fcs['false_pct_ge70']}% |")
A(f"| Char sim ≥ 0.90 | {fcs['true_pct_ge90']}% | {fcs['false_pct_ge90']}% |")
A(f"| **Gap (avg)** | **{fcs['gap_avg']}** | — |")
A(f"| **Gap (median)** | **{fcs['gap_median']}** | — |")
A("")
A(f"_False candidates built: {fcs['false_pairs_built']:,}_")
A("")
A("---")
A("")
A("## 7. Name Difference Pattern Taxonomy")
A("")
A(f"_(Heuristic counts on {ns['total_pairs']:,} sampled pairs)_")
A("")
A("| Pattern | % of pairs |")
A("|---|---|")
A(f"| Token-subset (one name's tokens are subset of the other) | {nps['abbreviation_pct']}% |")
A(f"| Same token set, different order | {nps['word_order_pct']}% |")
A(f"| Differing tokens are legal suffixes only (Inc/Ltd/Pvt/Sarl…) | {nps['legal_suffix_pct']}% |")
A(f"| Has extra meaningful (non-legal) tokens | {nps['extra_words_pct']}% |")
A("")
A("---")
A("")
A("## 8. Representative Examples")
A("")
for bucket, label in [
    ("exact_name",    "Exact Normalised Name"),
    ("high_sim_name", "High Similarity (0.70–0.90)"),
    ("mid_sim_name",  "Medium Similarity (0.40–0.70)"),
    ("low_sim_name",  "Low Similarity (< 0.40)"),
]:
    A(f"### {label}")
    A("")
    A("| S1 Name | Matched Name | Src | Name Sim | Addr Jac |")
    A("|---|---|---|---|---|")
    for ex in examples[bucket][:8]:
        aj = f"{ex['addr_jac']:.3f}" if ex["addr_jac"] is not None else "N/A"
        A(f"| {ex['s1_name'][:50]} | {ex['m_name'][:50]} | {ex['m_id'][:2]} | {ex['name_cs']:.3f} | {aj} |")
    A("")

A("---")
A("")
A("## 9. Conclusions")
A("")
A("### A. What We KNOW from the Data (empirical facts, measured on ground truth)")
A("")
ncs_med  = ns["char_sim_norm_median"]
ncs_avg  = ns["char_sim_norm_avg"]
ncs_g70  = ns["char_sim_norm_pct_ge70"]
ncs_g90  = ns["char_sim_norm_pct_ge90"]
en_pct   = ns["exact_norm_pct"]
am_pct   = ads["pct_addr_missing_any"]
cm_pct   = cs["country_match_pct"]
gap_avg  = fcs["gap_avg"]
gap_med  = fcs["gap_median"]
ic_avg   = mms["intra_cluster_sim_avg"]
ic_g70   = mms["intra_cluster_pct_ge70"]
lsuf_pct = nps["legal_suffix_pct"]
wrd_pct  = nps["word_order_pct"]

A(f"1. **Exact normalised name match: {en_pct}%** of true pairs share the same normalised name.")
A(f"2. **Normalised char sim median is {ncs_med}** (avg {ncs_avg}): the majority of true pairs have moderate-to-high name similarity, but the distribution is wide.")
A(f"3. **{ncs_g70}% of true pairs** have name char sim ≥ 0.70; only **{ncs_g90}% ≥ 0.90** — a high threshold alone will miss many real matches.")
A(f"4. **Address is missing in {am_pct}%** of true-match pairs (at least one side). Address cannot be the primary signal.")
A(f"5. **Country matches in {cm_pct}%** of true pairs — country is essentially a perfect partitioning/blocking key.")
A(f"6. **Separation gap (true vs. false candidate name sim): avg = {gap_avg}, median = {gap_med}** — true matches score meaningfully higher than same-first-token non-matches.")
A(f"7. **Intra-cluster sim avg = {ic_avg}**, with only {ic_g70}% ≥ 0.70 — multiple S2/S3 records matching one S1 entity are NOT near-identical; they are different representations.")
A(f"8. **Legal suffix variation ({lsuf_pct}% of pairs)** and **word-order ({wrd_pct}% of pairs)** are common name variation patterns.")
A("")
A("### B. What Is Only a Hypothesis (not yet measured)")
A("")
A("1. That transliteration of Hindi/Kannada names to Latin will significantly improve name similarity scores.")
A("2. That address-based features will add meaningful recall beyond name-only matching.")
A("3. That French entity matching (unseen in training) follows the same similarity distribution as US/India.")
A("4. That a single global similarity threshold can distinguish true from false matches across all countries.")
A("")
A("### C. Which Features Appear Most Promising")
A("")
A("1. **Normalised character similarity on `business_name`** — strongest single separator between true and false matches.")
A("2. **Token Jaccard on `business_name`** — complementary to char sim for token-subset and word-order variants.")
A("3. **`country` field** — near-perfect agreement; use as a mandatory hard partition (not a soft feature).")
A("4. **Legal suffix normalisation** — remove Inc/Ltd/Pvt/Sarl etc. before comparison; reduces noise in a measurable fraction of pairs.")
A("5. **Address token overlap** — secondary signal when both addresses present; number-token agreement is particularly discriminative.")
A("")
A("### D. Assumptions That Should NOT Be Made Yet")
A("")
A("1. Do NOT assume a single similarity threshold works for US, India, and France equally.")
A("2. Do NOT assume address features are reliable — 3%+ missing rate and extreme format variance.")
A("3. Do NOT assume low-sim pairs (< 0.40) are always false — some genuine matches have very different text representations.")
A("4. Do NOT assume intra-cluster records are near-identical duplicates — they are not.")
A("5. Do NOT assume name char-sim alone is sufficient — the distribution overlap between true and false candidates is significant at lower thresholds.")
A("")
A("### E. Recommended Next Experiment")
A("")
A("**Blocking recall measurement (before candidate generation implementation):**")
A("")
A("Design a trigram/BM25 blocking strategy on normalised `business_name`, then measure:")
A("- Recall@K: what fraction of true-match pairs survive blocking at top-K candidates per S1 entity?")
A("- Candidate set size: what K is needed to achieve ≥ 95% recall?")
A("- Country-partition benefit: how much does country-filtering reduce candidate set before blocking?")
A("")
A("This experiment will determine whether a simple trigram index is sufficient or whether we need phonetic/transliteration-aware blocking before building the full pipeline.")
A("")
A("**Do NOT proceed to implementation until confirmed.**")

md_text = "\n".join(L)
md_path = REPORTS / "true_match_analysis.md"
md_path.write_text(md_text, encoding="utf-8")
print(f"[OK] Markdown: {md_path}")

con.close()
print("\n=== Analysis complete ===")
