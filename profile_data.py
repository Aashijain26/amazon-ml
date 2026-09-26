"""
Amazon ML Challenge 2026 - Business Entity Resolution
Data Profiling Script  v2 – uses DuckDB for speed + stdlib csv for sampling
DOES NOT modify any original files.
Outputs:
  reports/data_profile.json
  reports/data_profile.md
"""

import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import duckdb

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT    = Path(r"C:\Users\forli\.vscode\amazon ml challenge")
DATASET = ROOT / "dataset"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

TRAIN_DIR = DATASET / "train"
TEST_DIR  = DATASET / "test"

FILES = {
    "train_source1":      TRAIN_DIR / "train_source1.tsv",
    "train_source2":      TRAIN_DIR / "train_source2.tsv",
    "train_source3":      TRAIN_DIR / "train_source3.tsv",
    "train_ground_truth": TRAIN_DIR / "train_ground_truth.tsv",
    "test_source1":       TEST_DIR  / "test_source1.tsv",
    "test_source2":       TEST_DIR  / "test_source2.tsv",
    "test_source3":       TEST_DIR  / "test_source3.tsv",
}

SEP = "\t"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 ** 2), 2)


def read_header(path: Path) -> list:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f, delimiter=SEP)
        return next(reader)


def first_n_rows(path: Path, n: int = 5) -> list:
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter=SEP)
        for i, row in enumerate(reader):
            if i >= n:
                break
            rows.append(dict(row))
    return rows


def duckdb_profile(con, name: str, path: Path, headers: list) -> dict:
    """Use DuckDB to profile a single TSV file efficiently."""
    p = str(path).replace("\\", "/")
    
    # --- row count ---
    row_count = con.execute(
        f"SELECT COUNT(*) FROM read_csv('{p}', delim='\\t', header=true, quote='', ignore_errors=true)"
    ).fetchone()[0]

    # --- detect entity_id and country columns ---
    entity_id_col = next((h for h in headers if "entity_id" in h.lower()), None)
    country_col   = next((h for h in headers if "country" in h.lower()), None)

    # --- entity_id uniqueness ---
    entity_stats = {}
    if entity_id_col:
        safe_col = f'"{entity_id_col}"'
        res = con.execute(f"""
            SELECT COUNT(*) AS total, COUNT(DISTINCT {safe_col}) AS unique_ids
            FROM read_csv('{p}', delim='\\t', header=true, quote='', ignore_errors=true)
        """).fetchone()
        entity_stats = {
            "total": res[0],
            "unique": res[1],
            "duplicates": res[0] - res[1],
            "is_unique": res[0] == res[1],
        }

    # --- country distribution (top 30) ---
    country_dist = {}
    if country_col:
        safe_col = f'"{country_col}"'
        rows = con.execute(f"""
            SELECT COALESCE(NULLIF(TRIM({safe_col}), ''), '<MISSING>') AS country,
                   COUNT(*) AS cnt
            FROM read_csv('{p}', delim='\\t', header=true, quote='', ignore_errors=true)
            GROUP BY 1
            ORDER BY cnt DESC
            LIMIT 30
        """).fetchall()
        country_dist = {r[0]: r[1] for r in rows}

    # --- missing value rates ---
    null_parts = []
    for col in headers:
        safe_col = f'"{col}"'
        null_parts.append(
            f"SUM(CASE WHEN {safe_col} IS NULL OR TRIM(CAST({safe_col} AS VARCHAR)) = '' THEN 1 ELSE 0 END) AS \"{col}_null\""
        )
    null_query = f"""
        SELECT {', '.join(null_parts)}
        FROM read_csv('{p}', delim='\\t', header=true, quote='', ignore_errors=true)
    """
    null_row = con.execute(null_query).fetchone()
    missing_rates = {}
    for i, col in enumerate(headers):
        cnt = null_row[i] if null_row[i] is not None else 0
        missing_rates[col] = {
            "null_count": cnt,
            "rate_pct": round(100 * cnt / row_count, 2) if row_count else 0,
        }

    # --- sample rows (use OFFSET to get rows from the middle too) ---
    sample = first_n_rows(path, 5)

    return {
        "file": str(path),
        "size_mb": file_size_mb(path),
        "columns": headers,
        "num_columns": len(headers),
        "row_count": row_count,
        "entity_id_col": entity_id_col,
        "entity_id_stats": entity_stats,
        "country_col": country_col,
        "country_distribution": country_dist,
        "missing_rates": missing_rates,
        "sample_rows": sample,
    }


def profile_ground_truth(con, path: Path) -> dict:
    headers = read_header(path)
    p = str(path).replace("\\", "/")

    # column detection
    src1_col    = next((h for h in headers if "source1" in h.lower() or "src1" in h.lower()), headers[0])
    matched_col = next((h for h in headers if "matched" in h.lower() or "entity_ids" in h.lower()), 
                       headers[1] if len(headers) > 1 else headers[0])

    print(f"    GT columns   : {headers}")
    print(f"    source1 col  : {src1_col}")
    print(f"    matched col  : {matched_col}")

    sample = first_n_rows(path, 5)

    # Load via DuckDB; parse matched column as pipe-sep string
    safe_s1  = f'"{src1_col}"'
    safe_mat = f'"{matched_col}"'

    row_count = con.execute(
        f"SELECT COUNT(*) FROM read_csv('{p}', delim='\\t', header=true, quote='', ignore_errors=true)"
    ).fetchone()[0]

    # Pull matched column to count matches per entity
    # DuckDB can split strings efficiently
    match_dist = Counter()
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter=SEP)
        for row in reader:
            raw = row.get(matched_col, "").strip()
            if not raw or raw.lower() in ("nan", "null", "none"):
                n = 0
            else:
                parts = [p.strip() for p in raw.replace(",", "|").split("|") if p.strip()]
                n = len(parts)
            match_dist[n] += 1

    zero_m  = match_dist.get(0, 0)
    one_m   = match_dist.get(1, 0)
    multi_m = sum(v for k, v in match_dist.items() if k > 1)

    dist_summary = {}
    for k in sorted(match_dist.keys()):
        label = str(k) if k <= 10 else "10+"
        dist_summary[label] = dist_summary.get(label, 0) + match_dist[k]

    return {
        "file": str(path),
        "size_mb": file_size_mb(path),
        "columns": headers,
        "source1_id_col": src1_col,
        "matched_col": matched_col,
        "total_source1_entities": row_count,
        "zero_matches": zero_m,
        "one_match": one_m,
        "multi_matches": multi_m,
        "match_count_distribution": dist_summary,
        "sample_rows": sample,
    }


# ---------------------------------------------------------------------------
# Markdown report builder
# ---------------------------------------------------------------------------

def build_markdown(results: dict) -> str:
    lines = []
    A = lines.append

    A("# Amazon ML Challenge 2026 – Data Profile Report")
    A(f"\n_Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}_\n")

    A("---\n")
    A("## 1. File Inventory\n")
    A("| File | Path | Size (MB) | Exists | Columns |")
    A("|---|---|---|---|---|")
    for name, info in results["file_inventory"].items():
        exists = "✓" if info["exists"] else "✗ MISSING"
        A(f"| {name} | `{Path(info['path']).name}` | {info['size_mb']} | {exists} | {info['num_columns']} |")

    A("\n---\n")
    A("## 2. Directory Structure\n")
    A("```")
    A("amazon ml challenge/")
    A("├── dataset/")
    A("│   ├── train/")
    A("│   │   ├── train_source1.tsv")
    A("│   │   ├── train_source2.tsv")
    A("│   │   ├── train_source3.tsv")
    A("│   │   └── train_ground_truth.tsv")
    A("│   └── test/")
    A("│       ├── test_source1.tsv")
    A("│       ├── test_source2.tsv")
    A("│       └── test_source3.tsv")
    A("└── reports/")
    A("    ├── data_profile.md")
    A("    └── data_profile.json")
    A("```\n")

    A("---\n")
    A("## 3. Schema & Column Names\n")
    for name, info in results["file_inventory"].items():
        A(f"### `{name}`")
        A(f"**Columns ({info['num_columns']}):** `{'`, `'.join(info['columns'])}`\n")

    A("---\n")
    A("## 4. Row Counts & File Sizes\n")
    A("| File | Size (MB) | Row Count |")
    A("|---|---|---|")
    for name, prof in results.get("source_profiles", {}).items():
        A(f"| {name} | {prof['size_mb']} | {prof['row_count']:,} |")
    gt = results.get("ground_truth", {})
    if gt:
        A(f"| train_ground_truth | {gt['size_mb']} | {gt['total_source1_entities']:,} |")

    A("\n---\n")
    A("## 5. Entity ID Uniqueness\n")
    A("| File | Entity ID Col | Total | Unique | Duplicates | Is Unique? |")
    A("|---|---|---|---|---|---|")
    for name, prof in results.get("source_profiles", {}).items():
        es = prof.get("entity_id_stats", {})
        if es:
            A(f"| {name} | `{prof['entity_id_col']}` | {es['total']:,} | {es['unique']:,} | {es['duplicates']:,} | {'✓ YES' if es['is_unique'] else '✗ NO'} |")

    A("\n---\n")
    A("## 6. Country Distribution (Top 20)\n")
    for name, prof in results.get("source_profiles", {}).items():
        cd = prof.get("country_distribution", {})
        if cd:
            A(f"### `{name}` (country col: `{prof['country_col']}`)")
            A("| Country | Count |")
            A("|---|---|")
            for country, cnt in list(cd.items())[:20]:
                A(f"| {country} | {cnt:,} |")
            A("")

    A("---\n")
    A("## 7. Missing Value Rates\n")
    for name, prof in results.get("source_profiles", {}).items():
        A(f"### `{name}`")
        A("| Column | Null Count | Rate % |")
        A("|---|---|---|")
        for col, stats in prof.get("missing_rates", {}).items():
            flag = " ⚠️" if stats["rate_pct"] > 10 else ""
            A(f"| {col} | {stats['null_count']:,} | {stats['rate_pct']}%{flag} |")
        A("")

    A("---\n")
    A("## 8. Ground Truth Analysis\n")
    if gt:
        A(f"- **Source 1 ID column:** `{gt['source1_id_col']}`")
        A(f"- **Matched entities column:** `{gt['matched_col']}`")
        A(f"- **Total Source 1 entities:** {gt['total_source1_entities']:,}")
        A(f"- **Entities with 0 matches:** {gt['zero_matches']:,}  ({round(100*gt['zero_matches']/gt['total_source1_entities'],2)}%)")
        A(f"- **Entities with 1 match:** {gt['one_match']:,}  ({round(100*gt['one_match']/gt['total_source1_entities'],2)}%)")
        A(f"- **Entities with 2+ matches:** {gt['multi_matches']:,}  ({round(100*gt['multi_matches']/gt['total_source1_entities'],2)}%)")
        A(f"\n### Match Count Distribution")
        A("| # Matches | # Source1 Entities |")
        A("|---|---|")
        for k, v in gt["match_count_distribution"].items():
            A(f"| {k} | {v:,} |")

    A("\n---\n")
    A("## 9. Sample Records\n")
    for name, rows in results.get("samples", {}).items():
        A(f"### `{name}` – first 5 rows")
        if rows:
            headers = list(rows[0].keys())
            A("| " + " | ".join(headers) + " |")
            A("| " + " | ".join(["---"] * len(headers)) + " |")
            for row in rows:
                vals = [str(v)[:60].replace("|", "\\|") for v in row.values()]
                A("| " + " | ".join(vals) + " |")
        A("")

    A("---\n")
    A("## 10. Key Findings & Strategy Implications\n")
    A("> To be filled in after profiling completes.\n")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    con = duckdb.connect()
    results = {}

    print("=" * 70)
    print("Amazon ML Challenge 2026 – Data Profiling  (DuckDB edition)")
    print("=" * 70)

    # 1. File inventory
    print("\n[1] FILE INVENTORY")
    file_inventory = {}
    for name, path in FILES.items():
        exists  = path.exists()
        size    = file_size_mb(path) if exists else 0
        headers = read_header(path) if exists else []
        file_inventory[name] = {
            "path": str(path), "exists": exists,
            "size_mb": size, "columns": headers, "num_columns": len(headers),
        }
        status = "✓" if exists else "✗ MISSING"
        print(f"  {status}  {name:30s}  {size:>8.1f} MB   cols={len(headers)}")
    results["file_inventory"] = file_inventory

    # 2. Source profiles
    print("\n[2] SOURCE PROFILES")
    SOURCE_NAMES = [k for k in FILES if k != "train_ground_truth"]
    source_profiles = {}
    for name in SOURCE_NAMES:
        path = FILES[name]
        if not path.exists():
            print(f"  SKIP {name} – missing"); continue
        headers = file_inventory[name]["columns"]
        print(f"\n  [{name}] {file_inventory[name]['size_mb']} MB …", flush=True)
        t0 = time.time()
        prof = duckdb_profile(con, name, path, headers)
        elapsed = round(time.time() - t0, 1)
        source_profiles[name] = prof
        print(f"    rows        : {prof['row_count']:,}")
        print(f"    entity_col  : {prof['entity_id_col']}")
        print(f"    id unique?  : {prof['entity_id_stats'].get('is_unique', 'N/A')}")
        print(f"    id dupes    : {prof['entity_id_stats'].get('duplicates', 'N/A')}")
        print(f"    country_col : {prof['country_col']}")
        top5 = list(prof['country_distribution'].items())[:5]
        print(f"    top countries: {top5}")
        print(f"    done in {elapsed}s")
    results["source_profiles"] = source_profiles

    # 3. Ground truth
    print("\n[3] GROUND TRUTH ANALYSIS")
    gt_path = FILES["train_ground_truth"]
    if gt_path.exists():
        gt = profile_ground_truth(con, gt_path)
        results["ground_truth"] = gt
        print(f"    total src1 entities : {gt['total_source1_entities']:,}")
        print(f"    zero matches        : {gt['zero_matches']:,}")
        print(f"    one match           : {gt['one_match']:,}")
        print(f"    multi matches       : {gt['multi_matches']:,}")
        print(f"    distribution        : {gt['match_count_distribution']}")

    # 4. Samples
    print("\n[4] COLLECTING SAMPLES")
    samples = {}
    for name, path in FILES.items():
        if path.exists():
            samples[name] = first_n_rows(path, 5)
            print(f"  {name}: {len(samples[name])} rows sampled")
    results["samples"] = samples

    # Save JSON
    json_path = REPORTS / "data_profile.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n[✓] Saved JSON: {json_path}")

    # Build & save Markdown
    md = build_markdown(results)
    md_path = REPORTS / "data_profile.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[✓] Saved MD:   {md_path}")

    con.close()
    print("\nDone.")
    return results


if __name__ == "__main__":
    main()
