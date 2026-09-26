import os
import sys
import csv
import argparse
from pathlib import Path

csv.field_size_limit(sys.maxsize)

def validate(matching_path, candidate_path, test_dir):
    print("=" * 70)
    print("SUBMISSION VALIDATION SCRIPT")
    print("=" * 70)
    print(f"Matching file:  {matching_path}")
    print(f"Candidate file: {candidate_path}")
    print(f"Test directory: {test_dir}")
    print("-" * 70)

    # 1. Check test_source1.tsv
    s1_path = Path(test_dir) / "test_source1.tsv"
    if not s1_path.exists():
        print(f"ERROR: {s1_path} not found.")
        sys.exit(1)

    print("[Step 1] Loading ground-truth test S1 IDs...")
    test_s1_ids = []
    with open(s1_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            test_s1_ids.append(row['entity_id'])
    
    expected_s1_count = len(test_s1_ids)
    test_s1_set = set(test_s1_ids)
    print(f"  Total test S1 IDs: {expected_s1_count:,}")

    # 2. Check candidate_pairs.tsv
    cand_file = Path(candidate_path)
    if not cand_file.exists():
        print(f"ERROR: Candidate file {candidate_path} does not exist.")
        sys.exit(1)

    print("\n[Step 2] Validating candidate_pairs.tsv...")
    cand_s1_seen = set()
    s1_to_cands = {}
    total_candidates = 0
    cand_line_count = 0

    with open(cand_file, 'r', encoding='utf-8') as f:
        header = f.readline().rstrip('\r\n').split('\t')
        if header != ['source1_entity_id', 'candidate_entity_ids']:
            print(f"ERROR: Invalid header in {candidate_path}. Expected ['source1_entity_id', 'candidate_entity_ids'], got {header}")
            sys.exit(1)

        for line_num, line in enumerate(f, start=2):
            parts = line.rstrip('\r\n').split('\t')
            if len(parts) != 2:
                print(f"ERROR: Line {line_num} in {candidate_path} does not have exactly 2 columns: {line[:100]}")
                sys.exit(1)
            
            sid, cands_str = parts[0], parts[1]
            if sid in cand_s1_seen:
                print(f"ERROR: Duplicate S1 ID {sid} at line {line_num} in {candidate_path}")
                sys.exit(1)
            cand_s1_seen.add(sid)
            cand_line_count += 1

            if cands_str:
                cands_list = [c.strip() for c in cands_str.split(',') if c.strip()]
                # Check for duplicates in candidate list
                if len(cands_list) != len(set(cands_list)):
                    print(f"ERROR: Duplicate candidate IDs for {sid} at line {line_num} in {candidate_path}")
                    sys.exit(1)
                # Check all start with S2 or S3
                for cid in cands_list:
                    if not (cid.startswith('S2') or cid.startswith('S3')):
                        print(f"ERROR: Invalid candidate ID {cid} for {sid} at line {line_num} (must start with S2 or S3)")
                        sys.exit(1)
                total_candidates += len(cands_list)
                s1_to_cands[sid] = set(cands_list)
            else:
                s1_to_cands[sid] = set()

    if cand_line_count != expected_s1_count:
        print(f"ERROR: {candidate_path} has {cand_line_count:,} rows, expected {expected_s1_count:,}")
        sys.exit(1)
    if cand_s1_seen != test_s1_set:
        diff = len(test_s1_set - cand_s1_seen)
        print(f"ERROR: {candidate_path} is missing {diff:,} S1 entities.")
        sys.exit(1)
    print(f"  candidate_pairs.tsv validated successfully! Total candidate pairs: {total_candidates:,}")

    # 3. Check matching_results.tsv
    match_file = Path(matching_path)
    if not match_file.exists():
        print(f"ERROR: Matching file {matching_path} does not exist.")
        sys.exit(1)

    print("\n[Step 3] Validating matching_results.tsv...")
    match_s1_seen = set()
    total_matches = 0
    zero_match_s1_count = 0
    match_line_count = 0

    with open(match_file, 'r', encoding='utf-8') as f:
        header = f.readline().rstrip('\r\n').split('\t')
        if header != ['source1_entity_id', 'matched_entity_ids']:
            print(f"ERROR: Invalid header in {matching_path}. Expected ['source1_entity_id', 'matched_entity_ids'], got {header}")
            sys.exit(1)

        for line_num, line in enumerate(f, start=2):
            parts = line.rstrip('\r\n').split('\t')
            if len(parts) == 1:
                sid = parts[0]
                matches_str = ""
            elif len(parts) == 2:
                sid, matches_str = parts[0], parts[1]
            else:
                print(f"ERROR: Line {line_num} in {matching_path} has {len(parts)} columns: {line[:100]}")
                sys.exit(1)

            if sid in match_s1_seen:
                print(f"ERROR: Duplicate S1 ID {sid} at line {line_num} in {matching_path}")
                sys.exit(1)
            match_s1_seen.add(sid)
            match_line_count += 1

            if matches_str:
                m_list = [m.strip() for m in matches_str.split(',') if m.strip()]
                # Check for duplicates in matches
                if len(m_list) != len(set(m_list)):
                    print(f"ERROR: Duplicate match IDs for {sid} at line {line_num} in {matching_path}")
                    sys.exit(1)
                
                # Check that every match is in candidates
                allowed_cands = s1_to_cands.get(sid, set())
                for mid in m_list:
                    if not (mid.startswith('S2') or mid.startswith('S3')):
                        print(f"ERROR: Invalid match ID {mid} for {sid} at line {line_num} (must start with S2 or S3)")
                        sys.exit(1)
                    if mid not in allowed_cands:
                        print(f"ERROR: Predicted match {mid} for {sid} at line {line_num} NOT in candidate set!")
                        sys.exit(1)
                total_matches += len(m_list)
            else:
                zero_match_s1_count += 1

    if match_line_count != expected_s1_count:
        print(f"ERROR: {matching_path} has {match_line_count:,} rows, expected {expected_s1_count:,}")
        sys.exit(1)
    if match_s1_seen != test_s1_set:
        diff = len(test_s1_set - match_s1_seen)
        print(f"ERROR: {matching_path} is missing {diff:,} S1 entities.")
        sys.exit(1)

    print(f"  matching_results.tsv validated successfully! Total predicted matches: {total_matches:,}")

    # Summary
    print("\n" + "=" * 70)
    print("ALL VALIDATION CHECKS PASSED PERFECTLY!")
    print(f"  Total S1 rows:                    {expected_s1_count:,}")
    print(f"  Total candidate pairs:            {total_candidates:,}")
    print(f"  Total predicted matches:          {total_matches:,}")
    print(f"  S1 entities with 0 matches:       {zero_match_s1_count:,} ({zero_match_s1_count/expected_s1_count:.2%})")
    print(f"  Candidate file size:              {cand_file.stat().st_size / (1024*1024):.2f} MB")
    print(f"  Matching file size:               {match_file.stat().st_size / (1024*1024):.2f} MB")
    print("=" * 70)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Validate submission files.")
    parser.add_argument('--matching', required=True, help="Path to matching_results.tsv")
    parser.add_argument('--candidate', required=True, help="Path to candidate_pairs.tsv")
    parser.add_argument('--test-dir', required=True, help="Path to test directory containing test_source1.tsv")
    args = parser.parse_args()

    validate(args.matching, args.candidate, args.test_dir)
