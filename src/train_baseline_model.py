"""
Model Training and Threshold Optimization for Amazon Entity Resolution
Evaluates GBDT binary classification on candidate pairs from the 10,000 S1 validation sample.
Calculates per-S1 Macro F0.5 competition metric across unseen S1 entities.
"""

import os
import sys
import csv
import time
import math
import random
import ctypes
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
S2_PARQUET = REPORTS / "features_10k_s2.parquet"
S3_PARQUET = REPORTS / "features_10k_s3.parquet"

# Peak RAM tracker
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
    """
    Computes S1 entity F0.5 score with strict competition rules:
    - 0 GT, 0 Pred -> 1.0
    - 0 GT, >0 Pred -> 0.0
    - >0 GT, 0 Pred -> 0.0
    - Otherwise: 1.25 * P * R / (0.25 * P + R)
    """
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
    start_time = time.time()
    print("=" * 85)
    print("AMAZON ENTITY RESOLUTION: MODEL TRAINING & THRESHOLD OPTIMIZATION (10K S1)")
    print("=" * 85)

    # ---------------------------------------------------------
    # 1. Environment and Library Inspection
    # ---------------------------------------------------------
    print("\n[Step 1] Inspecting Environment...")
    print(f"  LightGBM version: {lgb.__version__}")
    print(f"  NumPy version: {np.__version__}")
    print(f"  Polars version: {pl.__version__}")
    print(f"  CPU Cores: {os.cpu_count()}")
    print("  Selected Model: LightGBM GBDT (binary classification)")
    print("  Rationale: Permissive MIT license, efficient histogram GBDT on CPU, native categorical")
    print("             feature support, fast inference and scale_pos_weight handling.")

    # ---------------------------------------------------------
    # 2. Load Ground Truth and 10,000 S1 sample
    # ---------------------------------------------------------
    print("\n[Step 2] Loading Ground Truth and 10k deterministic S1 sample...")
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

    total_gt_matches_10k = sum(len(v) for v in gt_dict.values())
    print(f"  Total ground-truth matches for 10k S1: {total_gt_matches_10k:,}")

    # ---------------------------------------------------------
    # 3. Grouped Train/Validation Split (80/20 by S1 ID)
    # ---------------------------------------------------------
    print("\n[Step 3] Performing Grouped Train/Validation Split (Seed=42)...")
    rng = random.Random(42)
    s1_shuffled = list(s1_10k)
    rng.shuffle(s1_shuffled)

    train_s1 = set(s1_shuffled[:8000])
    val_s1 = set(s1_shuffled[8000:])
    val_s1_list = s1_shuffled[8000:]

    assert len(train_s1 & val_s1) == 0, "Leakage detected: train and val S1 sets overlap!"
    print(f"  Train S1 entities: {len(train_s1):,}")
    print(f"  Validation S1 entities: {len(val_s1):,}")

    val_gt_count = sum(len(gt_dict[sid]) for sid in val_s1)
    print(f"  Total ground truth matches in 2,000 validation S1 entities: {val_gt_count:,}")

    # ---------------------------------------------------------
    # 4. Load & Prepare Features from Parquet
    # ---------------------------------------------------------
    print("\n[Step 4] Loading candidate features from Parquet...")
    t_load = time.time()

    # Define feature columns
    ignore_cols = {'source1_entity_id', 'candidate_entity_id', 'label'}
    cat_cols = ['country_pair', 'source']
    
    # Read schema from S2
    sample_df = pl.read_parquet(S2_PARQUET, n_rows=1)
    feature_cols = [c for c in sample_df.columns if c not in ignore_cols]
    print(f"  Identified {len(feature_cols)} feature columns: {feature_cols}")

    # Memory-efficient loading per partition
    train_dfs = []
    val_dfs = []

    for name, path in [('S2', S2_PARQUET), ('S3', S3_PARQUET)]:
        print(f"  Reading {name} candidates ({path.name})...")
        df = pl.read_parquet(path)
        
        # Filter train and val
        df_tr = df.filter(pl.col('source1_entity_id').is_in(train_s1))
        df_val = df.filter(pl.col('source1_entity_id').is_in(val_s1))
        del df
        
        train_dfs.append(df_tr)
        val_dfs.append(df_val)
        print(f"    {name} -> Train rows: {len(df_tr):,}, Val rows: {len(df_val):,}")

    train_df = pl.concat(train_dfs)
    val_df = pl.concat(val_dfs)
    del train_dfs, val_dfs

    print(f"  Full dataset assembled in {time.time()-t_load:.2f}s:")
    print(f"    Total train rows: {len(train_df):,}")
    print(f"    Total val rows:   {len(val_df):,}")

    # Encode categorical features
    # country_pair: 'US_US' -> 0, 'India_India' -> 1
    # source: 'S2' -> 0, 'S3' -> 1
    country_pair_map = {'US_US': 0, 'India_India': 1}
    source_map = {'S2': 0, 'S3': 1}

    train_df = train_df.with_columns([
        pl.col('country_pair').replace_strict(country_pair_map, return_dtype=pl.Int32),
        pl.col('source').replace_strict(source_map, return_dtype=pl.Int32),
    ])
    val_df = val_df.with_columns([
        pl.col('country_pair').replace_strict(country_pair_map, return_dtype=pl.Int32),
        pl.col('source').replace_strict(source_map, return_dtype=pl.Int32),
    ])

    # Convert all feature columns to float32 for model training
    train_features = train_df.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()
    val_features = val_df.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()

    y_train = train_df['label'].to_numpy().astype(np.int32)
    y_val = val_df['label'].to_numpy().astype(np.int32)

    # Validation metadata for evaluation and export
    val_meta = {
        'source1_entity_id': val_df['source1_entity_id'].to_list(),
        'candidate_entity_id': val_df['candidate_entity_id'].to_list(),
        'label': y_val,
        'source': val_df['source'].to_list(), # 0: S2, 1: S3
    }

    # Summary counts
    train_pos = int(np.sum(y_train == 1))
    train_neg = int(np.sum(y_train == 0))
    val_pos = int(np.sum(y_val == 1))
    val_neg = int(np.sum(y_val == 0))

    scale_pos_weight = train_neg / train_pos

    print("\n--- Grouped Split Statistics ---")
    print(f"  Train S1 Entities:     {len(train_s1):,}")
    print(f"  Validation S1 Entities:{len(val_s1):,}")
    print(f"  Train candidate rows:  {len(y_train):,}")
    print(f"  Validation cand rows:  {len(y_val):,}")
    print(f"  Train positive labels: {train_pos:,} ({train_pos/len(y_train):.4%})")
    print(f"  Validation pos labels: {val_pos:,} ({val_pos/len(y_val):.4%})")
    print(f"  Train negative labels: {train_neg:,}")
    print(f"  Validation neg labels: {val_neg:,}")
    print(f"  Class Imbalance Ratio: 1 positive per {scale_pos_weight:.1f} negatives")
    print(f"  scale_pos_weight (A):  {scale_pos_weight:.3f}")

    # Blocking ceiling on validation set
    blocking_recall_val = val_pos / val_gt_count
    print(f"\n[Validation Blocking Recall Ceiling]: {val_pos:,} / {val_gt_count:,} = {blocking_recall_val:.4%}")

    # Free memory of raw polars dataframes
    del train_df
    # Keep val_df for error inspection later, or store needed columns
    val_feature_matrix = val_features

    # ---------------------------------------------------------
    # 5. Train Model A (Baseline with scale_pos_weight)
    # ---------------------------------------------------------
    print("\n[Step 5] Training LightGBM Model A (scale_pos_weight = {:.2f})...".format(scale_pos_weight))
    
    cat_indices = [feature_cols.index('country_pair'), feature_cols.index('source')]
    
    trn_data = lgb.Dataset(train_features, label=y_train, feature_name=feature_cols, categorical_feature=cat_indices)
    val_data = lgb.Dataset(val_features, label=y_val, reference=trn_data, feature_name=feature_cols, categorical_feature=cat_indices)

    params_A = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': -1,
        'min_child_samples': 50,
        'subsample': 0.8,
        'subsample_freq': 1,
        'colsample_bytree': 0.8,
        'scale_pos_weight': scale_pos_weight,
        'n_jobs': 4,
        'random_state': 42,
        'verbose': -1,
    }

    t0_trn = time.time()
    evals_result_A = {}
    model_A = lgb.train(
        params_A,
        trn_data,
        num_boost_round=300,
        valid_sets=[val_data],
        valid_names=['val'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=30, verbose=True),
            lgb.record_evaluation(evals_result_A),
        ]
    )
    t_trn_A = time.time() - t0_trn
    print(f"  Model A trained in {t_trn_A:.2f}s, best iteration: {model_A.best_iteration}")

    # Validation predictions for Model A
    val_preds_A = model_A.predict(val_features, num_iteration=model_A.best_iteration)
    auc_A = roc_auc_score(y_val, val_preds_A)
    prauc_A = average_precision_score(y_val, val_preds_A)
    logloss_A = log_loss(y_val, val_preds_A)
    print(f"  Model A Val ROC-AUC:  {auc_A:.5f}")
    print(f"  Model A Val PR-AUC:   {prauc_A:.5f}")
    print(f"  Model A Val LogLoss:  {logloss_A:.5f}")

    # ---------------------------------------------------------
    # 6. Train Model B (Unweighted / Moderately Weighted)
    # ---------------------------------------------------------
    # Test scale_pos_weight = 1.0 (unweighted baseline)
    print("\n[Step 6] Training LightGBM Model B (Unweighted: scale_pos_weight = 1.0)...")
    params_B = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'learning_rate': 0.05,
        'num_leaves': 31,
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
    t0_trn_B = time.time()
    evals_result_B = {}
    model_B = lgb.train(
        params_B,
        trn_data,
        num_boost_round=300,
        valid_sets=[val_data],
        valid_names=['val'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=30, verbose=True),
            lgb.record_evaluation(evals_result_B),
        ]
    )
    t_trn_B = time.time() - t0_trn_B
    print(f"  Model B trained in {t_trn_B:.2f}s, best iteration: {model_B.best_iteration}")
    val_preds_B = model_B.predict(val_features, num_iteration=model_B.best_iteration)
    auc_B = roc_auc_score(y_val, val_preds_B)
    prauc_B = average_precision_score(y_val, val_preds_B)
    logloss_B = log_loss(y_val, val_preds_B)
    print(f"  Model B Val ROC-AUC:  {auc_B:.5f}")
    print(f"  Model B Val PR-AUC:   {prauc_B:.5f}")
    print(f"  Model B Val LogLoss:  {logloss_B:.5f}")

    # We now evaluate both models against Macro F0.5
    # ---------------------------------------------------------
    # 7. Efficient Per-S1 Threshold Evaluation
    # ---------------------------------------------------------
    print("\n[Step 7] Setting up Per-S1 Candidate Grouping for Fast Threshold Search...")

    # Organize validation candidates by S1 ID
    val_s1_col = val_meta['source1_entity_id']
    val_cand_col = val_meta['candidate_entity_id']
    
    # Pre-index candidates by S1
    # For each S1 in val_s1: indices of candidate rows in val_features
    s1_to_row_idx = defaultdict(list)
    for idx, sid in enumerate(val_s1_col):
        s1_to_row_idx[sid].append(idx)

    print(f"  Validation S1 entities with >=1 candidate: {len(s1_to_row_idx):,} / {len(val_s1):,}")
    print(f"  Validation S1 entities with 0 candidates:  {len(val_s1) - len(s1_to_row_idx):,}")

    def evaluate_model_thresholds(val_probs, model_name, candidate_s1_list):
        """
        Evaluates a sequence of thresholds on validation predictions.
        Returns a list of dicts with detailed metrics.
        """
        s1_structures = []
        for sid in candidate_s1_list:
            gt_len = len(gt_dict[sid])
            indices = s1_to_row_idx.get(sid, [])
            if len(indices) == 0:
                s1_structures.append((sid, gt_len, np.array([], dtype=np.float32), np.array([], dtype=bool)))
            else:
                c_probs = val_probs[indices]
                is_gt = (y_val[indices] == 1)
                s1_structures.append((sid, gt_len, c_probs, is_gt))

        broad_grid = [
            0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.82, 0.84, 0.86,
            0.88, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999
        ]

        def run_grid(thresholds):
            results = []
            for tau in thresholds:
                f05_scores = []
                precisions = []
                recalls = []
                
                total_tp = 0
                total_fp = 0
                total_fn = 0
                total_pred_matches = 0
                
                s1_ge1_pred = 0
                s1_empty_pred = 0
                s1_fp_only = 0
                s1_tp = 0
                s1_no_match_correct = 0

                for sid, gt_len, c_probs, is_gt in s1_structures:
                    if len(c_probs) == 0:
                        # 0 candidates available
                        score = calc_s1_f05(0, 0, gt_len, gt_len)
                        f05_scores.append(score)
                        precisions.append(0.0 if gt_len > 0 else 1.0)
                        recalls.append(0.0 if gt_len > 0 else 1.0)
                        total_fn += gt_len
                        s1_empty_pred += 1
                        if gt_len == 0:
                            s1_no_match_correct += 1
                        continue

                    # Mask for candidates >= tau
                    pred_mask = (c_probs >= tau)
                    n_pred = int(np.sum(pred_mask))
                    total_pred_matches += n_pred

                    if n_pred == 0:
                        s1_empty_pred += 1
                        score = calc_s1_f05(0, 0, gt_len, gt_len)
                        f05_scores.append(score)
                        precisions.append(0.0 if gt_len > 0 else 1.0)
                        recalls.append(0.0 if gt_len > 0 else 1.0)
                        total_fn += gt_len
                        if gt_len == 0:
                            s1_no_match_correct += 1
                    else:
                        s1_ge1_pred += 1
                        tp = int(np.sum(is_gt & pred_mask))
                        fp = n_pred - tp
                        fn = gt_len - tp

                        total_tp += tp
                        total_fp += fp
                        total_fn += fn

                        if tp > 0:
                            s1_tp += 1
                        elif fp > 0:
                            s1_fp_only += 1

                        p = tp / n_pred
                        r = tp / gt_len if gt_len > 0 else 0.0
                        score = calc_s1_f05(tp, fp, fn, gt_len)
                        
                        f05_scores.append(score)
                        precisions.append(p)
                        recalls.append(r)

                macro_f05 = float(np.mean(f05_scores))
                macro_prec = float(np.mean(precisions))
                macro_rec = float(np.mean(recalls))

                micro_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
                micro_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0

                results.append({
                    'threshold': tau,
                    'macro_f05': macro_f05,
                    'macro_precision': macro_prec,
                    'macro_recall': macro_rec,
                    'micro_precision': micro_prec,
                    'micro_recall': micro_rec,
                    'total_predicted_matches': total_pred_matches,
                    's1_ge1_prediction': s1_ge1_pred,
                    's1_empty_prediction': s1_empty_pred,
                    's1_fp_only': s1_fp_only,
                    's1_tp': s1_tp,
                    's1_no_match_correct': s1_no_match_correct,
                    'total_tp': total_tp,
                    'total_fp': total_fp,
                    'total_fn': total_fn,
                })
            return results

        # Run broad grid
        res_broad = run_grid(broad_grid)
        best_broad = max(res_broad, key=lambda x: x['macro_f05'])
        best_tau = best_broad['threshold']

        # Fine grid around best_tau
        low_bound = max(0.01, best_tau - 0.05)
        high_bound = min(0.999, best_tau + 0.05)
        fine_grid = [round(t, 4) for t in np.linspace(low_bound, high_bound, 21)]
        fine_grid = sorted(list(set(broad_grid + fine_grid)))

        res_full = run_grid(fine_grid)
        res_full.sort(key=lambda x: x['threshold'])
        return res_full, s1_structures

    # Evaluate Model A
    print("  Evaluating Model A (scale_pos_weight) across threshold grid...")
    results_A, s1_structures_A = evaluate_model_thresholds(val_preds_A, "Model_A", val_s1_list)
    best_row_A = max(results_A, key=lambda x: x['macro_f05'])
    print(f"  >>> Model A Best Threshold: {best_row_A['threshold']} -> Macro F0.5: {best_row_A['macro_f05']:.4f}")
    print(f"      Macro Precision: {best_row_A['macro_precision']:.4f}, Macro Recall: {best_row_A['macro_recall']:.4f}")
    print(f"      Total Pred Matches: {best_row_A['total_predicted_matches']:,} (TP: {best_row_A['total_tp']:,}, FP: {best_row_A['total_fp']:,})")

    # Evaluate Model B
    print("  Evaluating Model B (unweighted) across threshold grid...")
    results_B, s1_structures_B = evaluate_model_thresholds(val_preds_B, "Model_B", val_s1_list)
    best_row_B = max(results_B, key=lambda x: x['macro_f05'])
    print(f"  >>> Model B Best Threshold: {best_row_B['threshold']} -> Macro F0.5: {best_row_B['macro_f05']:.4f}")
    print(f"      Macro Precision: {best_row_B['macro_precision']:.4f}, Macro Recall: {best_row_B['macro_recall']:.4f}")
    print(f"      Total Pred Matches: {best_row_B['total_predicted_matches']:,} (TP: {best_row_B['total_tp']:,}, FP: {best_row_B['total_fp']:,})")

    # Compare and select superior model
    if best_row_A['macro_f05'] >= best_row_B['macro_f05']:
        selected_model = model_A
        selected_name = "Model A (scale_pos_weight = {:.2f})".format(scale_pos_weight)
        selected_results = results_A
        selected_best = best_row_A
        selected_preds = val_preds_A
        selected_structures = s1_structures_A
        selected_tag = "A"
    else:
        selected_model = model_B
        selected_name = "Model B (unweighted, scale_pos_weight = 1.0)"
        selected_results = results_B
        selected_best = best_row_B
        selected_preds = val_preds_B
        selected_structures = s1_structures_B
        selected_tag = "B"

    print(f"\n=================================================================")
    print(f"SELECTED MODEL: {selected_name}")
    print(f"Best Threshold: {selected_best['threshold']} | Macro F0.5: {selected_best['macro_f05']:.4f}")
    print(f"=================================================================")

    # Save the selected baseline model
    model_save_path = MODELS / "matcher_lgbm_10k_baseline.txt"
    selected_model.save_model(str(model_save_path))
    print(f"  Saved baseline model to {model_save_path}")

    # Save threshold results CSV
    csv_out_path = REPORTS / "model_threshold_results_10k.csv"
    with open(csv_out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(selected_results[0].keys()))
        writer.writeheader()
        writer.writerows(selected_results)
    print(f"  Saved threshold search results to {csv_out_path}")

    # ---------------------------------------------------------
    # 8. Save Validation Predictions Parquet
    # ---------------------------------------------------------
    pred_parquet_path = REPORTS / "model_validation_predictions_10k.parquet"
    print(f"\n[Step 8] Saving validation predictions to {pred_parquet_path.name}...")
    source_labels = ["S2" if s == 0 else "S3" for s in val_meta['source']]
    preds_df = pl.DataFrame({
        "source1_entity_id": val_meta['source1_entity_id'],
        "candidate_entity_id": val_meta['candidate_entity_id'],
        "label": val_meta['label'],
        "probability": selected_preds,
        "source": source_labels,
    })
    preds_df.write_parquet(pred_parquet_path, compression="zstd")
    print(f"  Saved {len(preds_df):,} validation predictions ({pred_parquet_path.stat().st_size / (1024*1024):.2f} MB).")

    # ---------------------------------------------------------
    # 9. Detailed Performance Breakdown by Match Count (0, 1, 2, 3, 4+)
    # ---------------------------------------------------------
    print("\n[Step 9] Performance Breakdown by Ground Truth Match Count...")
    best_tau = selected_best['threshold']

    # Group validation S1 entities by GT match count
    match_bins = {'0': [], '1': [], '2': [], '3': [], '4+': []}
    for sid, gt_len, c_probs, is_gt in selected_structures:
        if gt_len == 0:
            match_bins['0'].append((sid, gt_len, c_probs, is_gt))
        elif gt_len == 1:
            match_bins['1'].append((sid, gt_len, c_probs, is_gt))
        elif gt_len == 2:
            match_bins['2'].append((sid, gt_len, c_probs, is_gt))
        elif gt_len == 3:
            match_bins['3'].append((sid, gt_len, c_probs, is_gt))
        else:
            match_bins['4+'].append((sid, gt_len, c_probs, is_gt))

    match_group_stats = []
    print(f"{'Group':<8}{'S1 Count':<12}{'Avg F0.5':<12}{'Precision':<12}{'Recall':<12}{'Avg Pred Matches':<18}")
    print("-" * 75)
    for grp in ['0', '1', '2', '3', '4+']:
        items = match_bins[grp]
        n_items = len(items)
        if n_items == 0:
            continue
        scores = []
        precs = []
        recs = []
        pred_counts = []
        for sid, gt_len, c_probs, is_gt in items:
            if len(c_probs) == 0:
                score = calc_s1_f05(0, 0, gt_len, gt_len)
                scores.append(score)
                precs.append(0.0 if gt_len > 0 else 1.0)
                recs.append(0.0 if gt_len > 0 else 1.0)
                pred_counts.append(0)
                continue
            pred_mask = (c_probs >= best_tau)
            n_p = int(np.sum(pred_mask))
            pred_counts.append(n_p)
            tp = int(np.sum(is_gt & pred_mask))
            fp = n_p - tp
            fn = gt_len - tp
            p = tp / n_p if n_p > 0 else (0.0 if gt_len > 0 else 1.0)
            r = tp / gt_len if gt_len > 0 else (0.0 if n_p > 0 else 1.0)
            score = calc_s1_f05(tp, fp, fn, gt_len)
            scores.append(score)
            precs.append(p)
            recs.append(r)
        
        avg_f05 = float(np.mean(scores))
        avg_p = float(np.mean(precs))
        avg_r = float(np.mean(recs))
        avg_preds = float(np.mean(pred_counts))

        match_group_stats.append({
            'group': grp,
            's1_count': n_items,
            'avg_f05': avg_f05,
            'precision': avg_p,
            'recall': avg_r,
            'avg_preds': avg_preds
        })
        print(f"{grp:<8}{n_items:<12,}{avg_f05:<12.4f}{avg_p:<12.4f}{avg_r:<12.4f}{avg_preds:<18.2f}")

    # ---------------------------------------------------------
    # 10. Performance Breakdown by Source (S2, S3, Combined)
    # ---------------------------------------------------------
    print("\n[Step 10] Performance Breakdown by Source...")
    # Evaluate S2 only, S3 only, and Combined
    for src_name, src_code in [('Source 2 (S2)', 0), ('Source 3 (S3)', 1)]:
        # Filter candidate indices for that source
        src_mask = (np.array(val_meta['source']) == src_code)
        src_val_pos = int(np.sum((y_val == 1) & src_mask))
        src_pred_pos = int(np.sum((selected_preds >= best_tau) & src_mask))
        src_tp = int(np.sum((selected_preds >= best_tau) & (y_val == 1) & src_mask))
        src_fp = src_pred_pos - src_tp
        src_prec = src_tp / src_pred_pos if src_pred_pos > 0 else 0.0
        src_rec = src_tp / src_val_pos if src_val_pos > 0 else 0.0
        print(f"  {src_name}:")
        print(f"    Available candidate matches: {src_val_pos:,}")
        print(f"    Predicted matches (>= {best_tau}): {src_pred_pos:,} (TP: {src_tp:,}, FP: {src_fp:,})")
        print(f"    Micro Precision: {src_prec:.4%}")
        print(f"    Micro Candidate Recall: {src_rec:.4%}")

    # ---------------------------------------------------------
    # 11. Feature Importance (Top 20 Gain & Split)
    # ---------------------------------------------------------
    print("\n[Step 11] Feature Importance Analysis...")
    gain_imp = selected_model.feature_importance(importance_type='gain')
    split_imp = selected_model.feature_importance(importance_type='split')
    feat_imp = []
    for f, g, s in zip(feature_cols, gain_imp, split_imp):
        feat_imp.append({'feature': f, 'gain': g, 'split': s})
    feat_imp.sort(key=lambda x: x['gain'], reverse=True)

    print(f"{'Rank':<6}{'Feature Name':<38}{'Gain':<15}{'Gain %':<10}{'Split Count':<12}")
    print("-" * 80)
    total_gain = sum(x['gain'] for x in feat_imp)
    for idx, item in enumerate(feat_imp[:20], 1):
        gain_pct = (item['gain'] / total_gain) * 100 if total_gain > 0 else 0.0
        print(f"{idx:<6}{item['feature']:<38}{item['gain']:<15.2f}{gain_pct:<10.2f}%{item['split']:<12,}")

    # ---------------------------------------------------------
    # 12. High-Confidence Error Analysis (20 FP & 20 FN)
    # ---------------------------------------------------------
    print("\n[Step 12] High-Confidence Error Inspection...")
    
    # 1. False Positives with prob >= 0.95 (or highest prob FP if <20 >= 0.95)
    fp_mask = (y_val == 0) & (selected_preds >= 0.95)
    fp_indices = np.where(fp_mask)[0]
    print(f"  Total False Positives with probability >= 0.95: {len(fp_indices):,}")

    if len(fp_indices) < 20:
        # Fall back to top-prob FPs overall
        all_fp_indices = np.where(y_val == 0)[0]
        top_fp_idx = all_fp_indices[np.argsort(-selected_preds[all_fp_indices])[:20]]
    else:
        top_fp_idx = fp_indices[np.argsort(-selected_preds[fp_indices])[:20]]

    # 2. False Negatives with lowest prob among true candidates (y_val == 1)
    all_fn_mask = (y_val == 1) & (selected_preds < best_tau)
    fn_indices = np.where(all_fn_mask)[0]
    print(f"  Total False Negatives (present in candidates but < {best_tau}): {len(fn_indices):,}")
    top_fn_idx = fn_indices[np.argsort(selected_preds[fn_indices])[:20]]

    def extract_error_records(row_indices):
        records = []
        for idx in row_indices:
            row_dict = {
                'source1_entity_id': val_meta['source1_entity_id'][idx],
                'candidate_entity_id': val_meta['candidate_entity_id'][idx],
                'probability': float(selected_preds[idx]),
                'label': int(y_val[idx]),
                'source': 'S2' if val_meta['source'][idx] == 0 else 'S3',
            }
            # Pull specific similarity features
            for feat_name in [
                'normalized_name_exact', 'normalized_name_char_similarity',
                'normalized_name_token_jaccard', 'normalized_name_token_containment',
                'character_3gram_jaccard', 'normalized_address_exact',
                'normalized_address_char_similarity', 'normalized_address_token_jaccard',
                'normalized_address_token_containment', 'address_numeric_overlap',
                'address_numeric_overlap_count', 'country_match'
            ]:
                row_dict[feat_name] = float(val_feature_matrix[idx, feature_cols.index(feat_name)])
            records.append(row_dict)
        return records

    fp_records = extract_error_records(top_fp_idx)
    fn_records = extract_error_records(top_fn_idx)

    # ---------------------------------------------------------
    # 13. Generate Comprehensive Markdown Report
    # ---------------------------------------------------------
    print("\n[Step 13] Compiling reports/model_training_10k.md...")
    report_path = REPORTS / "model_training_10k.md"
    peak_ram = get_peak_memory_mb()
    total_pipeline_time = time.time() - start_time

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Baseline Model Training & Threshold Optimization Report (10,000-Row Sample)\n\n")
        f.write("## Executive Summary\n")
        f.write(f"A CPU-friendly gradient-boosted tree model was trained on candidate pairs generated from the deterministic 10,000 S1 validation sample. The model was evaluated against unseen S1 entities using a strict grouped split (8,000 train S1 vs. 2,000 validation S1 entities) and optimized against the official competition **Macro F0.5** metric across a comprehensive threshold search grid.\n\n")

        f.write("### Key Results\n")
        f.write(f"- **Primary Validation Metric (Unseen S1 Entities)**: **Macro F0.5 = {selected_best['macro_f05']:.4f}**\n")
        f.write(f"- **Optimal Probability Threshold**: **{best_tau}**\n")
        f.write(f"- **Macro Precision**: **{selected_best['macro_precision']:.4f}**\n")
        f.write(f"- **Macro Recall**: **{selected_best['macro_recall']:.4f}**\n")
        f.write(f"- **Validation Blocking Recall Ceiling**: **{blocking_recall_val:.2%}** ({val_pos:,} / {val_gt_count:,} true matches recalled by blocker)\n")
        f.write(f"- **Final Model Validation Recall**: **{selected_best['micro_recall']:.2%}** ({selected_best['total_tp']:,} / {val_gt_count:,} true matches recalled after thresholding)\n")
        f.write(f"- **Selected Architecture**: `{selected_name}`\n\n")

        f.write("---\n\n")
        f.write("## 1. Environment & Model Selection\n\n")
        f.write(f"- **Selected Library**: **LightGBM {lgb.__version__}**\n")
        f.write("- **Rationale**: Permissive MIT license, efficient histogram binning, native CPU multi-threading, native handling of categorical features (`country_pair`, `source`), and rapid evaluation speed.\n")
        f.write(f"- **Installed Environment**: LightGBM {lgb.__version__}, scikit-learn, NumPy {np.__version__}, Polars {pl.__version__}, DuckDB.\n\n")

        f.write("---\n\n")
        f.write("## 2. Dataset & Grouped Split Statistics\n\n")
        f.write("| Split Partition | S1 Entities | Total Candidate Rows | Positive Labels (`label=1`) | Negative Labels (`label=0`) | Positive Rate |\n")
        f.write("|---|---|---|---|---|---|\n")
        f.write(f"| **Train (80%)** | {len(train_s1):,} | {len(y_train):,} | {train_pos:,} | {train_neg:,} | {train_pos/len(y_train):.4%} |\n")
        f.write(f"| **Validation (20%)** | {len(val_s1):,} | {len(y_val):,} | {val_pos:,} | {val_neg:,} | {val_pos/len(y_val):.4%} |\n")
        f.write(f"| **Total Combined** | {len(s1_10k):,} | {len(y_train)+len(y_val):,} | {train_pos+val_pos:,} | {train_neg+val_neg:,} | {(train_pos+val_pos)/(len(y_train)+len(y_val)):.4%} |\n\n")
        f.write("> **Strict Grouping Guarantee**: 0 entity overlap between train and validation S1 sets. Evaluated strictly on the 2,000 unseen validation S1 entities.\n\n")

        f.write("---\n\n")
        f.write("## 3. Class Imbalance Strategy Comparison\n\n")
        f.write("| Model Configuration | Weighting Strategy | Val ROC-AUC | Val PR-AUC | Val LogLoss | Best Threshold | Best Macro F0.5 |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        f.write(f"| **Model A** | `scale_pos_weight = {scale_pos_weight:.2f}` | {auc_A:.5f} | {prauc_A:.5f} | {logloss_A:.5f} | {best_row_A['threshold']} | **{best_row_A['macro_f05']:.4f}** |\n")
        f.write(f"| **Model B** | `scale_pos_weight = 1.0` (unweighted) | {auc_B:.5f} | {prauc_B:.5f} | {logloss_B:.5f} | {best_row_B['threshold']} | **{best_row_B['macro_f05']:.4f}** |\n\n")

        f.write("---\n\n")
        f.write("## 4. Threshold Search & Metric Trajectory\n\n")
        f.write("The table below reports candidate matching decisions evaluated across broad and fine threshold grids on the 2,000 unseen S1 entities:\n\n")
        f.write("| Threshold | Macro F0.5 | Macro Precision | Macro Recall | Micro Precision | Micro Recall | Total Preds | S1 with Preds | S1 Empty | S1 TP | S1 FP-Only | S1 0-Match Correct |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for row in selected_results:
            is_best = "**" if row['threshold'] == best_tau else ""
            f.write(f"| {is_best}{row['threshold']}{is_best} | {is_best}{row['macro_f05']:.4f}{is_best} | {row['macro_precision']:.4f} | {row['macro_recall']:.4f} | {row['micro_precision']:.4f} | {row['micro_recall']:.4f} | {row['total_predicted_matches']:,} | {row['s1_ge1_prediction']:,} | {row['s1_empty_prediction']:,} | {row['s1_tp']:,} | {row['s1_fp_only']:,} | {row['s1_no_match_correct']:,} |\n")

        f.write("\n---\n\n")
        f.write("## 5. Blocking Ceiling vs. Final Model Recall\n\n")
        f.write(f"- **Theoretical Validation Ground Truth Matches**: **{val_gt_count:,}**\n")
        f.write(f"- **Matches Recalled by Blocker (Ceiling)**: **{val_pos:,} ({blocking_recall_val:.2%})**\n")
        f.write(f"- **Matches Retained by Classifier at Threshold {best_tau}**: **{selected_best['total_tp']:,} ({selected_best['total_tp']/val_gt_count:.2%} of GT, {selected_best['total_tp']/val_pos:.2%} of blocker candidates)**\n")
        f.write(f"- **Precision at Threshold {best_tau}**: **{selected_best['micro_precision']:.2%}** ({selected_best['total_tp']:,} TP / {selected_best['total_predicted_matches']:,} total predictions)\n")
        f.write(f"- **False Positives Admitted**: **{selected_best['total_fp']:,}** across 2,000 S1 entities\n\n")

        f.write("---\n\n")
        f.write("## 6. Performance Breakdown by Ground Truth Match Count\n\n")
        f.write(f"Evaluated at optimal threshold **{best_tau}** across match-count groups:\n\n")
        f.write("| GT Match Count | S1 Entities | Avg Macro F0.5 | Precision | Recall | Avg Predicted Matches |\n")
        f.write("|---|---|---|---|---|---|\n")
        for mg in match_group_stats:
            f.write(f"| **{mg['group']}** | {mg['s1_count']:,} | {mg['avg_f05']:.4f} | {mg['precision']:.4f} | {mg['recall']:.4f} | {mg['avg_preds']:.2f} |\n")

        f.write("\n---\n\n")
        f.write("## 7. Performance Breakdown by Source\n\n")
        s2_mask = (np.array(val_meta['source']) == 0)
        s3_mask = (np.array(val_meta['source']) == 1)
        s2_gt = int(np.sum((y_val == 1) & s2_mask))
        s3_gt = int(np.sum((y_val == 1) & s3_mask))
        s2_preds = int(np.sum((selected_preds >= best_tau) & s2_mask))
        s3_preds = int(np.sum((selected_preds >= best_tau) & s3_mask))
        s2_tp = int(np.sum((selected_preds >= best_tau) & (y_val == 1) & s2_mask))
        s3_tp = int(np.sum((selected_preds >= best_tau) & (y_val == 1) & s3_mask))

        f.write(f"| Source Partition | Candidate Matches Available | Predicted Matches (>= {best_tau}) | True Positives (TP) | False Positives (FP) | Micro Precision | Candidate Recall |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        f.write(f"| **Source 2 (S2)** | {s2_gt:,} | {s2_preds:,} | {s2_tp:,} | {s2_preds - s2_tp:,} | {s2_tp/s2_preds:.2%} | {s2_tp/s2_gt:.2%} |\n")
        f.write(f"| **Source 3 (S3)** | {s3_gt:,} | {s3_preds:,} | {s3_tp:,} | {s3_preds - s3_tp:,} | {s3_tp/s3_preds:.2%} | {s3_tp/s3_gt:.2%} |\n")
        f.write(f"| **Combined (S2 + S3)** | {val_pos:,} | {selected_best['total_predicted_matches']:,} | {selected_best['total_tp']:,} | {selected_best['total_fp']:,} | {selected_best['micro_precision']:.2%} | {selected_best['total_tp']/val_pos:.2%} |\n\n")

        f.write("---\n\n")
        f.write("## 8. Feature Importance (Top 20 Features by Gain)\n\n")
        f.write("| Rank | Feature Name | Gain | Gain Share (%) | Split Count |\n")
        f.write("|---|---|---|---|---|\n")
        for idx, item in enumerate(feat_imp[:20], 1):
            gain_pct = (item['gain'] / total_gain) * 100 if total_gain > 0 else 0.0
            f.write(f"| {idx} | `{item['feature']}` | {item['gain']:,.2f} | {gain_pct:.2f}% | {item['split']:,} |\n")

        f.write("\n---\n\n")
        f.write("## 9. High-Confidence Error Inspection\n\n")
        f.write("### A. Top High-Confidence False Positives (Probability >= 0.95 or Highest Ranked)\n\n")
        f.write("| S1 ID | Cand ID | Prob | Src | Name Sim | Name Jaccard | Addr Sim | Addr Jaccard | Addr Num Overlap | Country Match |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for rec in fp_records:
            f.write(f"| `{rec['source1_entity_id']}` | `{rec['candidate_entity_id']}` | {rec['probability']:.4f} | {rec['source']} | {rec['normalized_name_char_similarity']:.3f} | {rec['normalized_name_token_jaccard']:.3f} | {rec['normalized_address_char_similarity']:.3f} | {rec['normalized_address_token_jaccard']:.3f} | {int(rec['address_numeric_overlap'])} | {int(rec['country_match'])} |\n")

        f.write("\n### B. Top False Negatives (Lowest Probability Matches Present in Candidates)\n\n")
        f.write("| S1 ID | Cand ID | Prob | Src | Name Sim | Name Jaccard | Addr Sim | Addr Jaccard | Addr Num Overlap | Country Match |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for rec in fn_records:
            f.write(f"| `{rec['source1_entity_id']}` | `{rec['candidate_entity_id']}` | {rec['probability']:.4f} | {rec['source']} | {rec['normalized_name_char_similarity']:.3f} | {rec['normalized_name_token_jaccard']:.3f} | {rec['normalized_address_char_similarity']:.3f} | {rec['normalized_address_token_jaccard']:.3f} | {int(rec['address_numeric_overlap'])} | {int(rec['country_match'])} |\n")

        f.write("\n---\n\n")
        f.write("## 10. Resource Footprint & Saved Artifacts\n\n")
        f.write(f"- **Saved Model**: `models/matcher_lgbm_10k_baseline.txt`\n")
        f.write(f"- **Validation Predictions Parquet**: `reports/model_validation_predictions_10k.parquet` ({pred_parquet_path.stat().st_size / (1024*1024):.2f} MB, {len(preds_df):,} rows)\n")
        f.write(f"- **Threshold Evaluation CSV**: `reports/model_threshold_results_10k.csv`\n")
        f.write(f"- **Peak RAM**: {peak_ram} MB\n")
        f.write(f"- **Total Training & Evaluation Runtime**: {total_pipeline_time / 60:.2f} minutes\n")

    print(f"  Markdown report generated at {report_path}")
    print("\nTraining and threshold optimization completed successfully.")

if __name__ == '__main__':
    main()
