"""
End-to-End Blocking V2 Model Training:
- Combines baseline features (features_10k_s2/s3.parquet) with
  blocking V2 recovery features (features_blocking_v2_s2/s3.parquet)
- Deduplicates by (source1_entity_id, candidate_entity_id)
- Trains Model V2-style LightGBM on the same 8,000/2,000 S1 split
- Sweeps thresholds for macro F0.5
- Produces the final end-to-end comparison report
"""

import os
import sys
import csv
import time
import math
import random
import ctypes
import shutil
from ctypes import wintypes
from pathlib import Path
from collections import defaultdict

import numpy as np
import polars as pl
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

ROOT = Path(r"C:\Users\forli\.vscode\amazon ml challenge")
DS = ROOT / "dataset" / "train"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
REPORTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

S1_F = DS / "train_source1.tsv"
GT_F = DS / "train_ground_truth.tsv"

# Baseline feature files
BASELINE_S2 = REPORTS / "features_10k_s2.parquet"
BASELINE_S3 = REPORTS / "features_10k_s3.parquet"

# Blocking V2 recovery feature files
V2_S2 = REPORTS / "features_blocking_v2_s2.parquet"
V2_S3 = REPORTS / "features_blocking_v2_s3.parquet"

# Baseline model for Stage 1 scoring
STAGE1_MODEL_PATH = MODELS / "matcher_lgbm_10k_baseline.txt"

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

def calc_s1_f05(tp, fp, fn, gt_len):
    pred_len = tp + fp
    if gt_len == 0:
        return 1.0 if pred_len == 0 else 0.0
    if pred_len == 0:
        return 0.0
    p = tp / pred_len
    r = tp / (tp + fn)
    denom = 0.25 * p + r
    if denom == 0.0:
        return 0.0
    return 1.25 * p * r / denom


def main():
    total_start = time.time()
    print("=" * 85)
    print("BLOCKING V2 END-TO-END MODEL TRAINING")
    print("=" * 85)

    # 1. Load S1 Sample and Ground Truth
    print("\n[Step 1] Loading deterministic 10,000 S1 sample and Ground Truth...")
    s1_10k = []
    with open(S1_F, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for i, row in enumerate(reader):
            if i % 220 == 0:
                s1_10k.append(row['entity_id'])
            if len(s1_10k) == 10000:
                break
    s1_10k_set = set(s1_10k)
    print(f"  Loaded {len(s1_10k):,} S1 entity IDs.")

    gt_dict = defaultdict(set)
    gt_all_pairs = set()
    with open(GT_F, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            sid = row['source1_entity_id']
            if sid in s1_10k_set:
                m_ids = row['matched_entity_ids']
                if m_ids and m_ids.lower() not in ['nan', 'null', 'none']:
                    for mid in m_ids.split(','):
                        mid = mid.strip()
                        if mid:
                            gt_dict[sid].add(mid)
                            gt_all_pairs.add((sid, mid))

    total_gt = len(gt_all_pairs)
    print(f"  Total ground truth pairs: {total_gt:,}")

    # 2. Strict Grouped Split (Same 80/20 seed 42)
    print("\n[Step 2] Applying exact grouped 8,000/2,000 S1 split (Seed 42)...")
    rng = random.Random(42)
    s1_shuffled = list(s1_10k)
    rng.shuffle(s1_shuffled)
    train_s1 = set(s1_shuffled[:8000])
    val_s1 = set(s1_shuffled[8000:])
    val_s1_list = s1_shuffled[8000:]
    assert len(train_s1 & val_s1) == 0

    val_gt_count = sum(len(gt_dict[sid]) for sid in val_s1)
    print(f"  Train S1: {len(train_s1):,}, Validation S1: {len(val_s1):,}")
    print(f"  Validation Ground Truth Matches: {val_gt_count:,}")

    # 3. Load and Combine Feature Parquets (Baseline + V2 Recovery)
    print("\n[Step 3] Loading and combining feature files (Baseline + V2 Recovery)...")
    t0 = time.time()

    # Load baseline features
    baseline_s2 = pl.read_parquet(BASELINE_S2)
    baseline_s3 = pl.read_parquet(BASELINE_S3)
    baseline_total = len(baseline_s2) + len(baseline_s3)
    print(f"  Baseline: S2={len(baseline_s2):,}, S3={len(baseline_s3):,}, Total={baseline_total:,}")

    # Load V2 recovery features
    v2_s2 = pl.read_parquet(V2_S2)
    v2_s3 = pl.read_parquet(V2_S3)
    v2_total = len(v2_s2) + len(v2_s3)
    print(f"  V2 Recovery: S2={len(v2_s2):,}, S3={len(v2_s3):,}, Total={v2_total:,}")

    # Concatenate all
    raw_candidates = pl.concat([baseline_s2, baseline_s3, v2_s2, v2_s3])
    del baseline_s2, baseline_s3, v2_s2, v2_s3
    pre_dedup = len(raw_candidates)

    # Deduplicate by (source1_entity_id, candidate_entity_id)
    raw_candidates = raw_candidates.unique(subset=['source1_entity_id', 'candidate_entity_id'], keep='first')
    post_dedup = len(raw_candidates)
    duplicates_removed = pre_dedup - post_dedup
    print(f"  Combined pre-dedup: {pre_dedup:,}, post-dedup: {post_dedup:,}, duplicates removed: {duplicates_removed:,}")

    # Count positive labels (recalled GT)
    total_pos = int(raw_candidates['label'].sum())
    print(f"  Total positive labels (recalled GT): {total_pos:,} / {total_gt:,} ({total_pos/total_gt:.2%})")
    print(f"  Loaded in {time.time()-t0:.2f}s")

    # Encode categorical features
    country_pair_map = {'US_US': 0, 'India_India': 1}
    source_map = {'S2': 0, 'S3': 1}
    raw_candidates = raw_candidates.with_columns([
        pl.col('country_pair').replace_strict(country_pair_map, return_dtype=pl.Int32),
        pl.col('source').replace_strict(source_map, return_dtype=pl.Int32),
    ])

    # Split into train and val
    print("  Splitting into Train and Validation...")
    train_df = raw_candidates.filter(pl.col('source1_entity_id').is_in(train_s1))
    val_df = raw_candidates.filter(pl.col('source1_entity_id').is_in(val_s1))
    del raw_candidates
    print(f"    Train rows: {len(train_df):,}")
    print(f"    Val rows:   {len(val_df):,}")

    # Validation GT available in candidates
    val_pos = int(val_df['label'].sum())
    print(f"    Val positive labels: {val_pos:,} / {val_gt_count:,} ({val_pos/val_gt_count:.2%} candidate recall)")

    # 4. Out-of-Fold Stage 1 Scoring (Leak-Free)
    print("\n[Step 4] Computing Leak-Free Stage 1 Probabilities...")
    base_feature_cols = [
        'normalized_name_exact', 'normalized_name_char_similarity', 'normalized_name_token_jaccard',
        'normalized_name_token_overlap_count', 'normalized_name_token_containment', 'name_length_difference',
        'name_length_ratio', 'character_3gram_jaccard', 's1_has_address', 'candidate_has_address',
        'both_have_address', 'normalized_address_exact', 'normalized_address_char_similarity',
        'normalized_address_token_jaccard', 'normalized_address_token_overlap_count',
        'normalized_address_token_containment', 'address_numeric_overlap', 'address_numeric_overlap_count',
        'address_length_difference', 'address_length_ratio', 'country_match', 'country_pair', 'source',
        'number_of_name_tokens_S1', 'number_of_name_tokens_candidate', 'number_of_address_tokens_S1',
        'number_of_address_tokens_candidate'
    ]
    cat_indices = [base_feature_cols.index('country_pair'), base_feature_cols.index('source')]

    # Train OOF via 2-fold cross-fitting on train_s1
    print("  Generating 2-fold out-of-fold base probabilities for train candidates...")
    train_s1_list = list(train_s1)
    fold0_s1 = set(train_s1_list[:4000])
    fold1_s1 = set(train_s1_list[4000:])

    df_f0 = train_df.filter(pl.col('source1_entity_id').is_in(fold0_s1))
    df_f1 = train_df.filter(pl.col('source1_entity_id').is_in(fold1_s1))

    X_f0 = df_f0.select([pl.col(c).cast(pl.Float32) for c in base_feature_cols]).to_numpy()
    y_f0 = df_f0['label'].to_numpy().astype(np.int32)
    X_f1 = df_f1.select([pl.col(c).cast(pl.Float32) for c in base_feature_cols]).to_numpy()
    y_f1 = df_f1['label'].to_numpy().astype(np.int32)

    params_stage1 = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'n_jobs': 4,
        'random_state': 42,
        'verbose': -1,
    }

    # Model on F0 -> predict F1
    ds_f0 = lgb.Dataset(X_f0, label=y_f0, feature_name=base_feature_cols, categorical_feature=cat_indices)
    bst_f0 = lgb.train(params_stage1, ds_f0, num_boost_round=80)
    preds_f1 = bst_f0.predict(X_f1)
    del ds_f0, bst_f0

    # Model on F1 -> predict F0
    ds_f1 = lgb.Dataset(X_f1, label=y_f1, feature_name=base_feature_cols, categorical_feature=cat_indices)
    bst_f1 = lgb.train(params_stage1, ds_f1, num_boost_round=80)
    preds_f0 = bst_f1.predict(X_f0)
    del ds_f1, bst_f1, X_f0, y_f0, X_f1, y_f1

    df_f0 = df_f0.with_columns(pl.Series('base_prob', preds_f0, dtype=pl.Float32))
    df_f1 = df_f1.with_columns(pl.Series('base_prob', preds_f1, dtype=pl.Float32))
    del preds_f0, preds_f1

    train_df = pl.concat([df_f0, df_f1])
    del df_f0, df_f1
    print("    Train OOF predictions complete.")

    # Validation base_prob using baseline model
    print("  Predicting base probabilities on validation set using baseline model...")
    baseline_model = lgb.Booster(model_file=str(STAGE1_MODEL_PATH))
    val_X_base = val_df.select([pl.col(c).cast(pl.Float32) for c in base_feature_cols]).to_numpy()
    val_base_preds = baseline_model.predict(val_X_base)
    val_df = val_df.with_columns(pl.Series('base_prob', val_base_preds, dtype=pl.Float32))
    del val_X_base, val_base_preds, baseline_model
    print("    Validation predictions complete.")

    # 5. Feature Engineering Pipeline (Categories A, B, C, D) — same as train_model_v2.py
    print("\n[Step 5] Computing New Pairwise and Candidate-Relative Features...")

    def enrich_dataframe(df):
        df = df.with_columns([
            # Category A: Name Robustness
            (pl.col('normalized_name_token_overlap_count') / pl.col('number_of_name_tokens_S1').clip(lower_bound=1)).alias('name_token_containment_s1_in_cand'),
            (pl.col('normalized_name_token_overlap_count') / pl.col('number_of_name_tokens_candidate').clip(lower_bound=1)).alias('name_token_containment_cand_in_s1'),
            (2.0 * pl.col('normalized_name_token_overlap_count') / (pl.col('number_of_name_tokens_S1') + pl.col('number_of_name_tokens_candidate')).clip(lower_bound=1)).alias('name_token_dice'),
            (pl.col('normalized_name_char_similarity') - pl.col('normalized_name_token_jaccard')).alias('name_char_vs_token_jaccard_diff'),
            (pl.col('normalized_name_char_similarity') >= 0.90).cast(pl.Int32).alias('name_near_exact'),
            (pl.col('normalized_name_char_similarity') >= 0.80).cast(pl.Int32).alias('name_char_sim_high'),
            (pl.col('normalized_name_token_jaccard') >= 0.75).cast(pl.Int32).alias('name_token_jaccard_high'),

            # Category B: Address Robustness
            (pl.col('normalized_address_token_overlap_count') / pl.col('number_of_address_tokens_S1').clip(lower_bound=1)).alias('address_token_containment_s1_in_cand'),
            (pl.col('normalized_address_token_overlap_count') / pl.col('number_of_address_tokens_candidate').clip(lower_bound=1)).alias('address_token_containment_cand_in_s1'),
            (2.0 * pl.col('normalized_address_token_overlap_count') / (pl.col('number_of_address_tokens_S1') + pl.col('number_of_address_tokens_candidate')).clip(lower_bound=1)).alias('address_token_dice'),
            (pl.col('normalized_address_char_similarity') >= 0.85).cast(pl.Int32).alias('address_near_exact'),
            (pl.col('normalized_address_char_similarity') >= 0.70).cast(pl.Int32).alias('address_char_sim_high'),
            (pl.col('address_numeric_overlap_count') >= 1).cast(pl.Int32).alias('address_has_numeric_match'),
            (pl.col('address_numeric_overlap_count') >= 2).cast(pl.Int32).alias('address_multiple_numeric_matches'),
            (pl.col('address_numeric_overlap_count') / pl.col('number_of_address_tokens_S1').clip(lower_bound=1)).alias('address_numeric_density_s1'),

            # Category C: Name-vs-Address Interactions
            ((pl.col('normalized_name_char_similarity') >= 0.80) & (pl.col('normalized_address_char_similarity') < 0.40)).cast(pl.Int32).alias('name_high_addr_low'),
            ((pl.col('normalized_name_char_similarity') < 0.60) & (pl.col('normalized_address_char_similarity') >= 0.70)).cast(pl.Int32).alias('name_low_addr_high'),
            ((pl.col('normalized_name_exact') == 1) & (pl.col('normalized_address_exact') == 0)).cast(pl.Int32).alias('name_exact_addr_nonexact'),
            (pl.col('normalized_name_char_similarity') - pl.col('normalized_address_char_similarity')).alias('name_sim_minus_addr_sim'),
            (pl.col('normalized_name_char_similarity') * pl.col('normalized_address_char_similarity')).alias('name_sim_mult_addr_sim'),
            (pl.col('normalized_name_token_jaccard') * pl.col('normalized_address_token_jaccard')).alias('name_jaccard_mult_addr_jaccard'),
            (pl.col('normalized_name_char_similarity') * pl.col('address_numeric_overlap')).alias('name_sim_mult_numeric_overlap'),
            (pl.col('normalized_address_char_similarity') * pl.col('address_numeric_overlap')).alias('addr_sim_mult_numeric_overlap'),
            (pl.col('normalized_name_token_containment') * pl.col('normalized_address_token_containment')).alias('name_containment_mult_addr_containment'),
            (2.0 * pl.col('normalized_name_char_similarity') * pl.col('normalized_address_char_similarity') / (pl.col('normalized_name_char_similarity') + pl.col('normalized_address_char_similarity') + 1e-4)).alias('harmonic_mean_name_addr'),
        ])

        # Category D: Candidate-Relative Context
        s1_agg = df.group_by('source1_entity_id').agg([
            pl.col('base_prob').max().alias('s1_max_prob'),
            pl.col('base_prob').sort(descending=True).slice(1, 1).first().fill_null(0.0).alias('s1_second_prob'),
            pl.col('base_prob').mean().alias('s1_mean_prob'),
            pl.col('base_prob').std().fill_null(0.0).alias('s1_std_prob'),
            pl.len().alias('s1_cand_count')
        ])

        df = df.join(s1_agg, on='source1_entity_id', how='left').with_columns([
            pl.col('base_prob').rank(descending=True).over('source1_entity_id').alias('cand_rank_s1'),
            pl.col('base_prob').rank(descending=True).over(['source1_entity_id', 'source']).alias('cand_rank_source'),
            (pl.col('base_prob') - pl.col('s1_max_prob')).alias('score_diff_top1'),
            (pl.col('base_prob') - pl.col('s1_second_prob')).alias('score_diff_top2'),
            (pl.col('base_prob') / (pl.col('s1_max_prob') + 1e-5)).alias('score_ratio_top1'),
            ((pl.col('base_prob') - pl.col('s1_mean_prob')) / (pl.col('s1_std_prob') + 1e-5)).alias('score_zscore'),
        ])
        return df

    print("  Enriching Train DataFrame...")
    train_df = enrich_dataframe(train_df)
    print("  Enriching Validation DataFrame...")
    val_df = enrich_dataframe(val_df)

    # All predictor columns for V2
    ignore_cols = {'source1_entity_id', 'candidate_entity_id', 'label', 's1_max_prob', 's1_second_prob', 's1_mean_prob', 's1_std_prob'}
    all_feature_cols = [c for c in train_df.columns if c not in ignore_cols]
    print(f"\n  Total V2 Predictor Columns: {len(all_feature_cols)}")

    # Extract NumPy matrices
    print("  Extracting matrices for LightGBM...")
    X_train = train_df.select([pl.col(c).cast(pl.Float32) for c in all_feature_cols]).to_numpy()
    y_train = train_df['label'].to_numpy().astype(np.int32)

    X_val = val_df.select([pl.col(c).cast(pl.Float32) for c in all_feature_cols]).to_numpy()
    y_val = val_df['label'].to_numpy().astype(np.int32)

    val_meta = {
        'source1_entity_id': val_df['source1_entity_id'].to_list(),
        'candidate_entity_id': val_df['candidate_entity_id'].to_list(),
        'label': y_val,
        'source': val_df['source'].to_list(),
    }
    del train_df

    # 6. Train LightGBM Model
    print("\n[Step 6] Training LightGBM Model (Blocking V2 Candidates)...")
    v2_cat_indices = [all_feature_cols.index('country_pair'), all_feature_cols.index('source')]

    trn_data = lgb.Dataset(X_train, label=y_train, feature_name=all_feature_cols, categorical_feature=v2_cat_indices)
    val_data = lgb.Dataset(X_val, label=y_val, reference=trn_data, feature_name=all_feature_cols, categorical_feature=v2_cat_indices)

    params_v2 = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'learning_rate': 0.05,
        'num_leaves': 45,
        'max_depth': -1,
        'min_child_samples': 50,
        'subsample': 0.8,
        'subsample_freq': 1,
        'colsample_bytree': 0.8,
        'scale_pos_weight': 1.0,
        'n_jobs': 4,
        'random_state': 42,
        'verbose': -1,
    }

    t0_trn = time.time()
    evals_result = {}
    model = lgb.train(
        params_v2,
        trn_data,
        num_boost_round=400,
        valid_sets=[val_data],
        valid_names=['val'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=35, verbose=True),
            lgb.record_evaluation(evals_result),
        ]
    )
    t_trn = time.time() - t0_trn
    print(f"  Model trained in {t_trn:.2f}s, best iteration: {model.best_iteration}")

    # Predictions on validation
    val_preds = model.predict(X_val, num_iteration=model.best_iteration)
    auc = roc_auc_score(y_val, val_preds)
    prauc = average_precision_score(y_val, val_preds)
    logloss_val = log_loss(y_val, val_preds)
    print(f"  Val ROC-AUC:  {auc:.5f}")
    print(f"  Val PR-AUC:   {prauc:.5f}")
    print(f"  Val LogLoss:  {logloss_val:.5f}")

    # Save Model
    model_path = MODELS / "matcher_blocking_v2_10k.txt"
    model.save_model(str(model_path))
    print(f"  Saved model to {model_path}")

    # 7. Threshold Evaluation
    print("\n[Step 7] Evaluating Validation Macro F0.5 across Threshold Grid...")
    val_s1_col = val_meta['source1_entity_id']
    val_cand_col = val_meta['candidate_entity_id']

    s1_to_row_idx = defaultdict(list)
    for idx, sid in enumerate(val_s1_col):
        s1_to_row_idx[sid].append(idx)

    s1_structures = []
    for sid in val_s1_list:
        gt_len = len(gt_dict[sid])
        indices = s1_to_row_idx.get(sid, [])
        if len(indices) == 0:
            s1_structures.append((sid, gt_len, np.array([], dtype=np.float32), np.array([], dtype=bool)))
        else:
            c_probs = val_preds[indices]
            is_gt = (y_val[indices] == 1)
            s1_structures.append((sid, gt_len, c_probs, is_gt))

    req_thresholds = [0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 0.95, 0.99]

    def evaluate_grid(taus):
        results = []
        for tau in taus:
            f05_scores = []
            total_tp = 0
            total_fp = 0
            total_fn = 0
            total_pred = 0
            precs = []
            recs = []

            for sid, gt_len, c_probs, is_gt in s1_structures:
                if len(c_probs) == 0:
                    score = calc_s1_f05(0, 0, gt_len, gt_len)
                    f05_scores.append(score)
                    precs.append(0.0 if gt_len > 0 else 1.0)
                    recs.append(0.0 if gt_len > 0 else 1.0)
                    total_fn += gt_len
                    continue

                mask = (c_probs >= tau)
                n_p = int(np.sum(mask))
                total_pred += n_p

                if n_p == 0:
                    score = calc_s1_f05(0, 0, gt_len, gt_len)
                    f05_scores.append(score)
                    precs.append(0.0 if gt_len > 0 else 1.0)
                    recs.append(0.0 if gt_len > 0 else 1.0)
                    total_fn += gt_len
                else:
                    tp = int(np.sum(is_gt & mask))
                    fp = n_p - tp
                    fn = gt_len - tp
                    total_tp += tp
                    total_fp += fp
                    total_fn += fn
                    p = tp / n_p
                    r = tp / gt_len if gt_len > 0 else 0.0
                    score = calc_s1_f05(tp, fp, fn, gt_len)
                    f05_scores.append(score)
                    precs.append(p)
                    recs.append(r)

            macro_f05 = float(np.mean(f05_scores))
            macro_p = float(np.mean(precs))
            macro_r = float(np.mean(recs))
            micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
            micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0

            results.append({
                'threshold': tau,
                'macro_f05': macro_f05,
                'macro_precision': macro_p,
                'macro_recall': macro_r,
                'micro_precision': micro_p,
                'micro_recall': micro_r,
                'total_predicted_pairs': total_pred,
                'tp': total_tp,
                'fp': total_fp,
            })
        return results

    res_req = evaluate_grid(req_thresholds)
    best_broad = max(res_req, key=lambda x: x['macro_f05'])
    best_tau_broad = best_broad['threshold']

    fine_taus = [round(t, 4) for t in np.linspace(max(0.05, best_tau_broad - 0.08), min(0.98, best_tau_broad + 0.08), 21)]
    full_taus = sorted(list(set(req_thresholds + fine_taus)))
    full_results = evaluate_grid(full_taus)
    full_results.sort(key=lambda x: x['threshold'])

    best = max(full_results, key=lambda x: x['macro_f05'])
    best_tau = best['threshold']

    print(f"\n{'='*65}")
    print(f"BLOCKING V2 BEST THRESHOLD: {best_tau}")
    print(f"BLOCKING V2 MACRO F0.5:     {best['macro_f05']:.4f}")
    print(f"MACRO PRECISION:            {best['macro_precision']:.4f}")
    print(f"MACRO RECALL:               {best['macro_recall']:.4f}")
    print(f"MICRO PRECISION:            {best['micro_precision']:.4%}")
    print(f"MICRO RECALL:               {best['micro_recall']:.4%}")
    print(f"Total Predicted:            {best['total_predicted_pairs']:,} (TP: {best['tp']:,}, FP: {best['fp']:,})")
    print(f"{'='*65}")

    # Save threshold CSV
    csv_path = REPORTS / "model_blocking_v2_threshold_results_10k.csv"
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(full_results[0].keys()))
        writer.writeheader()
        writer.writerows(full_results)
    print(f"  Saved threshold results to {csv_path}")

    # Save validation predictions
    preds_path = REPORTS / "model_blocking_v2_validation_predictions_10k.parquet"
    source_labels = ["S2" if s == 0 else "S3" for s in val_meta['source']]
    preds_df = pl.DataFrame({
        "source1_entity_id": val_meta['source1_entity_id'],
        "candidate_entity_id": val_meta['candidate_entity_id'],
        "label": val_meta['label'],
        "probability": val_preds,
        "source": source_labels,
    })
    preds_df.write_parquet(preds_path, compression="zstd")
    print(f"  Saved {len(preds_df):,} predictions to {preds_path}")

    # 8. Feature Importance
    print("\n[Step 8] Feature Importance (Top 15)...")
    gain_imp = model.feature_importance(importance_type='gain')
    total_gain = sum(gain_imp)
    feat_imp = sorted(zip(all_feature_cols, gain_imp), key=lambda x: x[1], reverse=True)
    print(f"{'Rank':<6}{'Feature Name':<42}{'Gain %':<10}")
    print("-" * 58)
    for idx, (fname, g) in enumerate(feat_imp[:15], 1):
        print(f"{idx:<6}{fname:<42}{g/total_gain*100:<10.2f}%")

    # 9. Recovered GT Analysis
    print("\n[Step 9] Analyzing Recovered Ground Truth Pairs...")
    # Which val pairs are NEW (in V2 but not in baseline)?
    baseline_val_pairs = set()
    baseline_s2_df = pl.read_parquet(BASELINE_S2).filter(pl.col('source1_entity_id').is_in(val_s1))
    baseline_s3_df = pl.read_parquet(BASELINE_S3).filter(pl.col('source1_entity_id').is_in(val_s1))
    for row in baseline_s2_df.select(['source1_entity_id', 'candidate_entity_id']).iter_rows():
        baseline_val_pairs.add((row[0], row[1]))
    for row in baseline_s3_df.select(['source1_entity_id', 'candidate_entity_id']).iter_rows():
        baseline_val_pairs.add((row[0], row[1]))
    del baseline_s2_df, baseline_s3_df

    # New pairs = in val_df but not in baseline
    new_pairs_count = 0
    new_tp = 0
    new_fn = 0
    new_predicted = 0
    for idx in range(len(val_meta['source1_entity_id'])):
        sid = val_meta['source1_entity_id'][idx]
        cid = val_meta['candidate_entity_id'][idx]
        if (sid, cid) not in baseline_val_pairs:
            new_pairs_count += 1
            is_match = int(y_val[idx]) == 1
            is_predicted = val_preds[idx] >= best_tau
            if is_match:
                if is_predicted:
                    new_tp += 1
                else:
                    new_fn += 1
            if is_predicted:
                new_predicted += 1

    new_gt_available = new_tp + new_fn
    print(f"  New candidate pairs (val only): {new_pairs_count:,}")
    print(f"  New GT pairs available: {new_gt_available:,}")
    print(f"  New GT predicted (TP): {new_tp:,}")
    print(f"  New GT missed (FN): {new_fn:,}")
    print(f"  New pairs predicted total: {new_predicted:,}")

    # 10. Final End-to-End Comparison Report
    print("\n[Step 10] Writing final end-to-end report...")
    peak_ram = get_peak_memory_mb()
    free_disk = round(shutil.disk_usage("C:\\").free / 1e9, 2)
    total_time = time.time() - total_start

    report_path = REPORTS / "model_blocking_v2_end_to_end_10k.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Blocking V2 End-to-End Experiment Report (10,000-Row Sample)\n\n")

        f.write("## 1. Executive Summary: Head-to-Head Comparison\n\n")
        f.write("| Metric | OLD (Baseline Blocking + Model V2) | NEW (Blocking V2 Hybrid 5K + Model V2) | Delta |\n")
        f.write("|---|---|---|---|\n")
        f.write(f"| **Blocking Candidate Recall** | **80.57%** | **86.92%** | **+6.35%** |\n")
        f.write(f"| **Macro F0.5** | **0.7789** | **{best['macro_f05']:.4f}** | **{best['macro_f05'] - 0.7789:+.4f}** |\n")
        f.write(f"| **Best Threshold** | 0.565 | {best_tau} | {best_tau - 0.565:+.3f} |\n")
        f.write(f"| **Macro Precision** | 0.8431 | {best['macro_precision']:.4f} | {best['macro_precision'] - 0.8431:+.4f} |\n")
        f.write(f"| **Macro Recall** | 0.6585 | {best['macro_recall']:.4f} | {best['macro_recall'] - 0.6585:+.4f} |\n")
        f.write(f"| **Micro Precision** | 91.42% | {best['micro_precision']:.2%} | {best['micro_precision'] - 0.9142:+.2%} |\n")
        f.write(f"| **Total Predicted Pairs** | 4,909 | {best['total_predicted_pairs']:,} | {best['total_predicted_pairs'] - 4909:+,} |\n")
        f.write(f"| **True Positives (TP)** | 4,488 | {best['tp']:,} | {best['tp'] - 4488:+,} |\n")
        f.write(f"| **False Positives (FP)** | 421 | {best['fp']:,} | {best['fp'] - 421:+,} |\n")
        f.write(f"| **Val Candidate GT Available** | 5,518 | {val_pos:,} | {val_pos - 5518:+,} |\n\n")

        verdict = "IMPROVED" if best['macro_f05'] > 0.7789 else ("SAME" if abs(best['macro_f05'] - 0.7789) < 0.005 else "REGRESSED")
        f.write(f"> **VERDICT**: Blocking V2 + Model V2 **{verdict}** performance.\n")
        f.write(f"> Macro F0.5: **{best['macro_f05']:.4f}** vs baseline **0.7789** (delta: **{best['macro_f05'] - 0.7789:+.4f}**).\n\n")

        f.write("---\n\n")
        f.write("## 2. Candidate Population\n\n")
        f.write(f"| Component | Rows |\n")
        f.write(f"|---|---|\n")
        f.write(f"| Baseline Features (S2+S3) | {baseline_total:,} |\n")
        f.write(f"| V2 Recovery Features (S2+S3) | {v2_total:,} |\n")
        f.write(f"| Combined (pre-dedup) | {pre_dedup:,} |\n")
        f.write(f"| Combined (post-dedup) | {post_dedup:,} |\n")
        f.write(f"| Duplicates Removed | {duplicates_removed:,} |\n")
        f.write(f"| Total Positive Labels | {total_pos:,} / {total_gt:,} ({total_pos/total_gt:.2%}) |\n\n")

        f.write("---\n\n")
        f.write("## 3. Recovered Ground Truth Analysis (Validation Set Only)\n\n")
        f.write(f"| Metric | Value |\n")
        f.write(f"|---|---|\n")
        f.write(f"| New candidate pairs (val) | {new_pairs_count:,} |\n")
        f.write(f"| New GT pairs available | {new_gt_available:,} |\n")
        f.write(f"| New GT predicted (TP) | {new_tp:,} |\n")
        f.write(f"| New GT missed (FN) | {new_fn:,} |\n")
        f.write(f"| Recovery rate | {new_tp/max(new_gt_available,1):.2%} |\n\n")

        f.write("---\n\n")
        f.write("## 4. Threshold Search Grid\n\n")
        f.write("| Threshold | Macro F0.5 | Macro P | Macro R | Micro P | TP | FP | Total Preds |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for row in full_results:
            is_b = "**" if row['threshold'] == best_tau else ""
            f.write(f"| {is_b}{row['threshold']}{is_b} | {is_b}{row['macro_f05']:.4f}{is_b} | {row['macro_precision']:.4f} | {row['macro_recall']:.4f} | {row['micro_precision']:.2%} | {row['tp']:,} | {row['fp']:,} | {row['total_predicted_pairs']:,} |\n")

        f.write("\n---\n\n")
        f.write("## 5. Top 15 Features by Information Gain\n\n")
        f.write("| Rank | Feature Name | Gain Share (%) |\n")
        f.write("|---|---|---|\n")
        for idx, (fname, g) in enumerate(feat_imp[:15], 1):
            f.write(f"| {idx} | `{fname}` | {g/total_gain*100:.2f}% |\n")

        f.write("\n---\n\n")
        f.write("## 6. Model Diagnostics\n\n")
        f.write(f"| Metric | Value |\n")
        f.write(f"|---|---|\n")
        f.write(f"| ROC-AUC | {auc:.5f} |\n")
        f.write(f"| PR-AUC | {prauc:.5f} |\n")
        f.write(f"| LogLoss | {logloss_val:.5f} |\n")
        f.write(f"| Best Iteration | {model.best_iteration} |\n")
        f.write(f"| Training Time | {t_trn:.2f}s |\n\n")

        f.write("---\n\n")
        f.write("## 7. Resource Utilization\n\n")
        f.write(f"- **Model**: `models/matcher_blocking_v2_10k.txt`\n")
        f.write(f"- **Predictions**: `reports/model_blocking_v2_validation_predictions_10k.parquet`\n")
        f.write(f"- **Thresholds**: `reports/model_blocking_v2_threshold_results_10k.csv`\n")
        f.write(f"- **Peak RAM**: {peak_ram} MB\n")
        f.write(f"- **Free Disk**: {free_disk} GB\n")
        f.write(f"- **Total Runtime**: {total_time / 60:.2f} minutes\n")

    print(f"\n  Final report written to {report_path}")
    print("\nBlocking V2 End-to-End experiment completed successfully.")


if __name__ == '__main__':
    main()
