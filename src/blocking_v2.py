import duckdb
import time
import json
from pathlib import Path

ROOT = Path(r"C:\Users\forli\.vscode\amazon ml challenge")
DS = ROOT / "dataset" / "train"
REPORTS = ROOT / "reports"
SRC = ROOT / "src"
DB_PATH = str(ROOT / "blocking_index.duckdb")

S1_F = str(DS / "train_source1.tsv").replace("\\", "/")
S2_F = str(DS / "train_source2.tsv").replace("\\", "/")
S3_F = str(DS / "train_source3.tsv").replace("\\", "/")
GT_F = str(DS / "train_ground_truth.tsv").replace("\\", "/")

def get_con():
    con = duckdb.connect(DB_PATH)
    con.execute("PRAGMA temp_directory='tmp_duckdb'")
    con.execute("PRAGMA max_temp_directory_size='6GiB'")
    con.execute("PRAGMA preserve_insertion_order=false")
    # Macros for native text processing
    con.execute("""
        CREATE MACRO IF NOT EXISTS norm_name(t) AS regexp_replace(lower(t), '[^a-z0-9\\s]', ' ', 'g');
        CREATE MACRO IF NOT EXISTS get_tokens(t) AS string_split(regexp_replace(norm_name(t), '\\s+', ' ', 'g'), ' ');
        CREATE MACRO IF NOT EXISTS clean_name(t) AS replace(norm_name(t), ' ', '');
        CREATE MACRO IF NOT EXISTS get_ngrams(t, n) AS list_transform(
            generate_series(1, GREATEST(1::BIGINT, CAST(length(clean_name(t)) - n + 1 AS BIGINT))),
            i -> substring(clean_name(t), CAST(i AS INTEGER), CAST(n AS INTEGER))
        );
    """)
    return con

def prepare_samples(con):
    print("Preparing deterministic samples...")
    con.execute("DROP TABLE IF EXISTS sample_tiny")
    con.execute(f"""
        CREATE TABLE sample_tiny AS
        SELECT entity_id, business_name, country
        FROM read_csv('{S1_F}', delim='\\t', header=true, quote='', ignore_errors=true)
        USING SAMPLE 1000 ROWS (RESERVOIR, 42)
    """)
    
    con.execute("DROP TABLE IF EXISTS sample_val")
    con.execute(f"""
        CREATE TABLE sample_val AS
        SELECT entity_id, business_name, country
        FROM read_csv('{S1_F}', delim='\\t', header=true, quote='', ignore_errors=true)
        USING SAMPLE 10000 ROWS (RESERVOIR, 42)
    """)
    
    con.execute("DROP TABLE IF EXISTS gt_flat")
    con.execute(f"""
        CREATE TABLE gt_flat AS
        SELECT 
            source1_entity_id as s1_id,
            UNNEST(string_split(matched_entity_ids, ',')) as matched_id
        FROM read_csv('{GT_F}', delim='\\t', header=true, quote='', ignore_errors=true)
        WHERE source1_entity_id IN (SELECT entity_id FROM sample_tiny UNION SELECT entity_id FROM sample_val)
          AND matched_entity_ids IS NOT NULL 
          AND matched_entity_ids != ''
          AND LOWER(matched_entity_ids) NOT IN ('nan','null','none')
    """)
    print("Samples ready.")

def run_experiment(con, strategy_name, sample_table):
    print(f"\n--- Running Evaluator: {strategy_name} ---")
    t0 = time.time()
    
    stats = con.execute(f"""
        WITH gt AS (
            SELECT s1_id, TRIM(matched_id) as matched_id, 
                   CASE WHEN TRIM(matched_id) LIKE 'S2-%' THEN 'S2' ELSE 'S3' END as m_source
            FROM gt_flat
            WHERE s1_id IN (SELECT entity_id FROM {sample_table})
              AND TRIM(matched_id) != ''
        ),
        s1_pool AS (
            SELECT entity_id as s1_id FROM {sample_table}
        ),
        cand_counts AS (
            SELECT s1_id, COUNT(DISTINCT m_id) as cnt
            FROM cands
            GROUP BY s1_id
        ),
        cands_all AS (
            SELECT p.s1_id, COALESCE(c.cnt, 0) as cand_cnt
            FROM s1_pool p
            LEFT JOIN cand_counts c ON p.s1_id = c.s1_id
        ),
        recall_eval AS (
            SELECT 
                g.s1_id,
                g.matched_id,
                g.m_source,
                CASE WHEN c.m_id IS NOT NULL THEN 1 ELSE 0 END as is_found
            FROM gt g
            LEFT JOIN cands c ON g.s1_id = c.s1_id AND g.matched_id = c.m_id
        )
        
        SELECT 
            (SELECT COUNT(*) FROM s1_pool) as s1_evaluated,
            (SELECT COUNT(*) FROM gt) as gt_pairs_evaluated,
            (SELECT SUM(is_found) FROM recall_eval) as gt_found,
            (SELECT COUNT(*) FROM gt WHERE m_source='S2') as gt_s2,
            (SELECT SUM(is_found) FROM recall_eval WHERE m_source='S2') as found_s2,
            (SELECT COUNT(*) FROM gt WHERE m_source='S3') as gt_s3,
            (SELECT SUM(is_found) FROM recall_eval WHERE m_source='S3') as found_s3,
            
            (SELECT AVG(cand_cnt) FROM cands_all) as mean_cands,
            (SELECT quantile_cont(cand_cnt, 0.5) FROM cands_all) as median_cands,
            (SELECT quantile_cont(cand_cnt, 0.9) FROM cands_all) as p90_cands,
            (SELECT quantile_cont(cand_cnt, 0.95) FROM cands_all) as p95_cands,
            (SELECT MAX(cand_cnt) FROM cands_all) as max_cands,
            (SELECT SUM(cand_cnt) FROM cands_all) as total_cands
    """).fetchone()
    
    res = {
        "strategy": strategy_name,
        "s1_entities_evaluated": stats[0],
        "ground_truth_pairs_evaluated": stats[1],
        "blocking_recall": round(stats[2] / stats[1], 4) if stats[1] else 0.0,
        "s2_blocking_recall": round(stats[4] / stats[3], 4) if stats[3] else 0.0,
        "s3_blocking_recall": round(stats[6] / stats[5], 4) if stats[5] else 0.0,
        "mean_candidates_per_s1": float(stats[7] or 0),
        "median_candidates_per_s1": float(stats[8] or 0),
        "p90_candidates_per_s1": float(stats[9] or 0),
        "p95_candidates_per_s1": float(stats[10] or 0),
        "maximum_candidates_per_s1": int(stats[11] or 0),
        "total_candidate_pairs": int(stats[12] or 0),
        "execution_time_sec": round(time.time() - t0, 1)
    }
    print(json.dumps(res, indent=2))
    return res

def test_token_strategy(con):
    print("\n========== TOKEN STRATEGY ==========")
    t0 = time.time()
    con.execute("DROP TABLE IF EXISTS idx_token")
    con.execute(f"""
        CREATE TABLE idx_token AS
        SELECT country, UNNEST(get_tokens(business_name)) as token, entity_id
        FROM read_csv('{S2_F}', delim='\\t', header=true, quote='', ignore_errors=true)
        WHERE country IS NOT NULL AND business_name IS NOT NULL
        UNION ALL
        SELECT country, UNNEST(get_tokens(business_name)) as token, entity_id
        FROM read_csv('{S3_F}', delim='\\t', header=true, quote='', ignore_errors=true)
        WHERE country IS NOT NULL AND business_name IS NOT NULL
    """)
    con.execute("DELETE FROM idx_token WHERE length(token) < 2 OR token IS NULL OR token = ''")
    print(f"Token index built in {time.time()-t0:.1f}s")
    
    all_results = []
    for sample_table in ['sample_tiny', 'sample_val']:
        con.execute("DROP TABLE IF EXISTS cands")
        con.execute(f"""
            CREATE TABLE cands AS
            SELECT DISTINCT s.entity_id as s1_id, i.entity_id as m_id
            FROM {sample_table} s,
                 UNNEST(get_tokens(s.business_name)) as t(token)
            JOIN idx_token i ON s.country = i.country AND t.token = i.token
            WHERE length(t.token) >= 2
        """)
        r = run_experiment(con, f"Tokens_{sample_table}", sample_table)
        all_results.append(r)

    con.execute("DROP TABLE idx_token")
    return all_results
    
def test_ngram_strategy(con, n):
    print(f"\n========== {n}-GRAM STRATEGY ==========")
    t0 = time.time()
    con.execute("DROP TABLE IF EXISTS idx_ngram")
    con.execute(f"""
        CREATE TABLE idx_ngram AS
        SELECT country, UNNEST(get_ngrams(business_name, {n})) as ngram, entity_id
        FROM read_csv('{S2_F}', delim='\\t', header=true, quote='', ignore_errors=true)
        WHERE country IS NOT NULL AND business_name IS NOT NULL
        UNION ALL
        SELECT country, UNNEST(get_ngrams(business_name, {n})) as ngram, entity_id
        FROM read_csv('{S3_F}', delim='\\t', header=true, quote='', ignore_errors=true)
        WHERE country IS NOT NULL AND business_name IS NOT NULL
    """)
    con.execute("DELETE FROM idx_ngram WHERE ngram IS NULL OR ngram = ''")
    print(f"{n}-gram index built in {time.time()-t0:.1f}s")
    
    all_results = []
    for sample_table in ['sample_tiny', 'sample_val']:
        con.execute("DROP TABLE IF EXISTS cands")
        con.execute(f"""
            CREATE TABLE cands AS
            SELECT DISTINCT s.entity_id as s1_id, i.entity_id as m_id
            FROM {sample_table} s,
                 UNNEST(get_ngrams(s.business_name, {n})) as t(ngram)
            JOIN idx_ngram i ON s.country = i.country AND t.ngram = i.ngram
            WHERE t.ngram IS NOT NULL
        """)
        r = run_experiment(con, f"{n}Grams_{sample_table}", sample_table)
        all_results.append(r)

    con.execute("DROP TABLE idx_ngram")
    return all_results

def main():
    con = get_con()
    prepare_samples(con)
    
    final_res = []
    final_res.extend(test_token_strategy(con))
    final_res.extend(test_ngram_strategy(con, 3))
    final_res.extend(test_ngram_strategy(con, 4))
    final_res.extend(test_ngram_strategy(con, 5))
    
    with open(REPORTS / "blocking_experiments.json", "w") as f:
        json.dump(final_res, f, indent=2)
    
    # Generate Markdown
    with open(REPORTS / "blocking_experiments.md", "w") as f:
        f.write("# Blocking Strategy Experiments\n\n")
        f.write("| Strategy | Recall | S2 Recall | S3 Recall | Avg Cands | Median | p90 | p95 | Max | Total Cands |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        
        # Only print the val samples to MD for clarity
        val_res = [r for r in final_res if "sample_val" in r["strategy"]]
        for r in val_res:
            f.write(f"| {r['strategy']} | {r['blocking_recall']:.4f} | {r['s2_blocking_recall']:.4f} | {r['s3_blocking_recall']:.4f} | {r['mean_candidates_per_s1']:,.1f} | {r['median_candidates_per_s1']} | {r['p90_candidates_per_s1']} | {r['p95_candidates_per_s1']} | {r['maximum_candidates_per_s1']} | {r['total_candidate_pairs']} |\n")

if __name__ == "__main__":
    main()
