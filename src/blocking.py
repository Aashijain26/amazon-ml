import duckdb
import time
import json
import os
import re
from pathlib import Path

ROOT = Path(r"C:\Users\forli\.vscode\amazon ml challenge")
DS = ROOT / "dataset" / "train"
REPORTS = ROOT / "reports"
SRC = ROOT / "src"
DB_PATH = str(ROOT / "blocking_freq.duckdb")

S1_F = str(DS / "train_source1.tsv").replace("\\", "/")
S2_F = str(DS / "train_source2.tsv").replace("\\", "/")
S3_F = str(DS / "train_source3.tsv").replace("\\", "/")
GT_F = str(DS / "train_ground_truth.tsv").replace("\\", "/")

def get_con():
    con = duckdb.connect(DB_PATH)
    con.execute("PRAGMA temp_directory='tmp_duckdb'")
    con.execute("PRAGMA max_temp_directory_size='5GiB'")
    con.execute("PRAGMA preserve_insertion_order=false")
    
    con.execute("""
        CREATE MACRO IF NOT EXISTS norm_name(t) AS regexp_replace(lower(t), '[^a-z0-9\\s]', ' ', 'g');
        CREATE MACRO IF NOT EXISTS get_tokens(t) AS string_split(regexp_replace(norm_name(t), '\\s+', ' ', 'g'), ' ');
        CREATE MACRO IF NOT EXISTS get_addr_nums(t) AS regexp_extract_all(t, '\\b\\d+\\b');
    """)
    return con

def run_experiment(con, strategy_name, query_chosen_tokens, query_chosen_nums=None):
    print(f"\nEvaluating: {strategy_name}")
    t0 = time.time()
    
    con.execute("DROP TABLE IF EXISTS chosen_tokens")
    con.execute(f"CREATE TEMP TABLE chosen_tokens AS {query_chosen_tokens}")
    
    if query_chosen_nums:
        con.execute("DROP TABLE IF EXISTS chosen_nums")
        con.execute(f"CREATE TEMP TABLE chosen_nums AS {query_chosen_nums}")
    
    # 1. Bounds check (Estimation)
    # Get token frequencies
    con.execute("DROP TABLE IF EXISTS bound_check")
    if query_chosen_nums:
        con.execute("""
            CREATE TEMP TABLE bound_check AS
            SELECT s1_id, SUM(freq) as max_cands
            FROM (
                SELECT s1_id, freq FROM chosen_tokens
                UNION ALL
                SELECT s1_id, freq FROM chosen_nums
            )
            GROUP BY s1_id
        """)
    else:
        con.execute("""
            CREATE TEMP TABLE bound_check AS
            SELECT s1_id, SUM(freq) as max_cands
            FROM chosen_tokens
            GROUP BY s1_id
        """)
        
    bounds = con.execute("SELECT COALESCE(MAX(max_cands), 0), COALESCE(SUM(max_cands), 0) FROM bound_check").fetchone()
    max_cands = bounds[0]
    total_cands = bounds[1]
    
    print(f"  [Bounds Check] Estimated Max Cands: {max_cands:,.0f} | Estimated Total Cands: {total_cands:,.0f}")
    if max_cands > 5000 or total_cands > 100000:
        print("  => FAILED: Safety limits exceeded. Skipping candidate materialization.")
        return {
            "strategy": strategy_name,
            "failed_safety_limits": True,
            "est_max_cands_per_s1": int(max_cands),
            "est_total_cands": int(total_cands)
        }
        
    # 2. Candidate Materialization
    print("  [Materializing Candidates]")
    con.execute("DROP TABLE IF EXISTS cands")
    
    cand_query = """
        SELECT c.s1_id, i.entity_id as m_id
        FROM chosen_tokens c
        JOIN idx_token i ON c.country = i.country AND c.token = i.token
    """
    
    if query_chosen_nums:
        cand_query = f"""
            SELECT s1_id, m_id FROM ({cand_query})
            UNION
            SELECT c.s1_id, i.entity_id as m_id
            FROM chosen_nums c
            JOIN idx_addr_num i ON c.country = i.country AND c.num = i.num
        """
        
    con.execute(f"CREATE TEMP TABLE cands AS SELECT DISTINCT s1_id, m_id FROM ({cand_query})")
    
    # 3. Evaluation
    stats = con.execute("""
        WITH gt AS (
            SELECT s1_id, matched_id, 
                   CASE WHEN matched_id LIKE 'S2-%' THEN 'S2' ELSE 'S3' END as m_source
            FROM gt_flat
        ),
        s1_pool AS (
            SELECT entity_id as s1_id FROM sample_smoke
        ),
        cand_counts AS (
            SELECT s1_id, COUNT(*) as cnt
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
                g.s1_id, g.matched_id, g.m_source,
                CASE WHEN c.m_id IS NOT NULL THEN 1 ELSE 0 END as is_found
            FROM gt g
            LEFT JOIN cands c ON g.s1_id = c.s1_id AND g.matched_id = c.m_id
        )
        SELECT 
            (SELECT COUNT(*) FROM gt) as gt_pairs_evaluated,
            (SELECT SUM(is_found) FROM recall_eval) as gt_found,
            (SELECT COUNT(*) FROM gt WHERE m_source='S2') as gt_s2,
            (SELECT SUM(is_found) FROM recall_eval WHERE m_source='S2') as found_s2,
            (SELECT COUNT(*) FROM gt WHERE m_source='S3') as gt_s3,
            (SELECT SUM(is_found) FROM recall_eval WHERE m_source='S3') as found_s3,
            (SELECT AVG(cand_cnt) FROM cands_all) as mean_cands,
            (SELECT quantile_cont(cand_cnt, 0.5) FROM cands_all) as median_cands,
            (SELECT MAX(cand_cnt) FROM cands_all) as max_cands,
            (SELECT SUM(cand_cnt) FROM cands_all) as total_cands
    """).fetchone()
    
    gt_total = stats[0]
    res = {
        "strategy": strategy_name,
        "failed_safety_limits": False,
        "blocking_recall": round(stats[1] / gt_total, 4) if gt_total else 0.0,
        "s2_blocking_recall": round(stats[3] / stats[2], 4) if stats[2] else 0.0,
        "s3_blocking_recall": round(stats[5] / stats[4], 4) if stats[4] else 0.0,
        "mean_candidates_per_s1": float(stats[6] or 0),
        "median_candidates_per_s1": float(stats[7] or 0),
        "maximum_candidates_per_s1": int(stats[8] or 0),
        "total_candidate_pairs": int(stats[9] or 0),
        "execution_time_sec": round(time.time() - t0, 1)
    }
    print(f"  => Recall: {res['blocking_recall']:.4f} | Avg Cands: {res['mean_candidates_per_s1']:.1f} | Max Cands: {res['maximum_candidates_per_s1']}")
    return res


def main():
    con = get_con()
    print("Setting up sample (100 rows)...")
    
    con.execute("DROP TABLE IF EXISTS sample_smoke")
    con.execute(f"""
        CREATE TABLE sample_smoke AS
        SELECT entity_id, business_name, business_address, country
        FROM read_csv('{S1_F}', delim='\\t', header=true, quote='', ignore_errors=true)
        USING SAMPLE 100 ROWS (RESERVOIR, 42)
    """)
    
    con.execute("DROP TABLE IF EXISTS gt_flat")
    con.execute(f"""
        CREATE TABLE gt_flat AS
        SELECT 
            source1_entity_id as s1_id,
            TRIM(UNNEST(string_split(matched_entity_ids, ','))) as matched_id
        FROM read_csv('{GT_F}', delim='\\t', header=true, quote='', ignore_errors=true)
        WHERE source1_entity_id IN (SELECT entity_id FROM sample_smoke)
          AND matched_entity_ids IS NOT NULL 
          AND matched_entity_ids != ''
    """)

    # We assume idx_token and token_freq ALREADY exist from the previous script run!
    # If not, they are on disk and we can query them.
    print("Verifying token index exists...")
    con.execute("SELECT COUNT(*) FROM token_freq").fetchone()
    
    # We need a small addr_num frequency index for Strategy 7.
    # To save space, we ONLY index the numbers that actually appear in sample_smoke.
    print("Building targeted address-number index...")
    con.execute("DROP TABLE IF EXISTS s1_nums")
    con.execute("""
        CREATE TEMP TABLE s1_nums AS 
        SELECT DISTINCT country, num 
        FROM sample_smoke, UNNEST(get_addr_nums(business_address)) as t(num)
        WHERE num != ''
    """)
    
    con.execute("DROP TABLE IF EXISTS idx_addr_num")
    con.execute(f"""
        CREATE TEMP TABLE idx_addr_num AS
        SELECT s.country, s.num, t.entity_id
        FROM s1_nums s
        JOIN read_csv('{S2_F}', delim='\\t', header=true, quote='', ignore_errors=true) t
          ON s.country = t.country AND contains(t.business_address, s.num)
        UNION ALL
        SELECT s.country, s.num, t.entity_id
        FROM s1_nums s
        JOIN read_csv('{S3_F}', delim='\\t', header=true, quote='', ignore_errors=true) t
          ON s.country = t.country AND contains(t.business_address, s.num)
    """)
    
    # And its frequency
    con.execute("DROP TABLE IF EXISTS num_freq")
    con.execute("""
        CREATE TEMP TABLE num_freq AS 
        SELECT country, num, COUNT(*) as freq 
        FROM idx_addr_num 
        GROUP BY country, num
    """)
    print("Targeted address index built.")
    
    results = []

    # 1. Freq_Cap_5000
    r = run_experiment(con, "1_Freq_Cap_5000", """
        SELECT s.entity_id as s1_id, s.country, t.token, f.freq
        FROM sample_smoke s, UNNEST(get_tokens(s.business_name)) as t(token)
        JOIN token_freq f ON s.country = f.country AND t.token = f.token
        WHERE f.freq <= 5000
    """)
    results.append(r)
    
    # 2. Freq_Cap_10000
    r = run_experiment(con, "2_Freq_Cap_10000", """
        SELECT s.entity_id as s1_id, s.country, t.token, f.freq
        FROM sample_smoke s, UNNEST(get_tokens(s.business_name)) as t(token)
        JOIN token_freq f ON s.country = f.country AND t.token = f.token
        WHERE f.freq <= 10000
    """)
    results.append(r)
    
    # 3. Freq_Cap_20000
    r = run_experiment(con, "3_Freq_Cap_20000", """
        SELECT s.entity_id as s1_id, s.country, t.token, f.freq
        FROM sample_smoke s, UNNEST(get_tokens(s.business_name)) as t(token)
        JOIN token_freq f ON s.country = f.country AND t.token = f.token
        WHERE f.freq <= 20000
    """)
    results.append(r)
    
    # 4. Rare_Top_1
    r = run_experiment(con, "4_Rare_Top_1", """
        WITH ranked AS (
            SELECT s.entity_id as s1_id, s.country, t.token, f.freq,
                   ROW_NUMBER() OVER(PARTITION BY s.entity_id ORDER BY f.freq ASC) as rn
            FROM sample_smoke s, UNNEST(get_tokens(s.business_name)) as t(token)
            JOIN token_freq f ON s.country = f.country AND t.token = f.token
        )
        SELECT s1_id, country, token, freq FROM ranked WHERE rn <= 1
    """)
    results.append(r)
    
    # 5. Rare_Top_2
    r = run_experiment(con, "5_Rare_Top_2", """
        WITH ranked AS (
            SELECT s.entity_id as s1_id, s.country, t.token, f.freq,
                   ROW_NUMBER() OVER(PARTITION BY s.entity_id ORDER BY f.freq ASC) as rn
            FROM sample_smoke s, UNNEST(get_tokens(s.business_name)) as t(token)
            JOIN token_freq f ON s.country = f.country AND t.token = f.token
        )
        SELECT s1_id, country, token, freq FROM ranked WHERE rn <= 2
    """)
    results.append(r)

    # 6. Hybrid: Freq_Cap_5000 + Rarest 1
    r = run_experiment(con, "6_Hybrid_Cap5000_Top1", """
        WITH all_tokens AS (
            SELECT s.entity_id as s1_id, s.country, t.token, f.freq
            FROM sample_smoke s, UNNEST(get_tokens(s.business_name)) as t(token)
            JOIN token_freq f ON s.country = f.country AND t.token = f.token
        ),
        ranked AS (
            SELECT s1_id, country, token, freq,
                   ROW_NUMBER() OVER(PARTITION BY s1_id ORDER BY freq ASC) as rn
            FROM all_tokens
        )
        SELECT DISTINCT s1_id, country, token, freq
        FROM (
            SELECT s1_id, country, token, freq FROM all_tokens WHERE freq <= 5000
            UNION ALL
            SELECT s1_id, country, token, freq FROM ranked WHERE rn = 1
        )
    """)
    results.append(r)

    # 7. Hybrid: Freq_Cap_10000 + AddrNum
    r = run_experiment(con, "7_Hybrid_Cap10000_AddrNum", 
        query_chosen_tokens="""
            SELECT s.entity_id as s1_id, s.country, t.token, f.freq
            FROM sample_smoke s, UNNEST(get_tokens(s.business_name)) as t(token)
            JOIN token_freq f ON s.country = f.country AND t.token = f.token
            WHERE f.freq <= 10000
        """,
        query_chosen_nums="""
            SELECT s.entity_id as s1_id, s.country, t.num, f.freq
            FROM sample_smoke s, UNNEST(get_addr_nums(s.business_address)) as t(num)
            JOIN num_freq f ON s.country = f.country AND t.num = f.num
        """
    )
    results.append(r)
    
    print("\nResults:")
    for r in results:
        if r["failed_safety_limits"]:
            print(f"- {r['strategy']}: FAILED LIMITS (Est Max {r['est_max_cands_per_s1']:,}, Est Total {r['est_total_cands']:,})")
        else:
            print(f"- {r['strategy']}: Recall {r['blocking_recall']:.4f} | Avg {r['mean_candidates_per_s1']:.1f} | Max {r['maximum_candidates_per_s1']}")

if __name__ == "__main__":
    main()
