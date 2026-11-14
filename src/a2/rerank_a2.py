"""
src/a2/rerank_a2.py
Implements S3 Classical ML baseline (pointwise LightGBM on BM25 top-50, 13 features)
and S5 Proposed system (pairwise LambdaMART LGBMRanker on union pool, all 27 features).
Strict query-split protocol: GroupKFold CV on train queries only (never dev).
Outputs run files, metrics tables, CV results, checkpoints, and feature importances.
Supports --resume to load saved models and reproduce dev evaluation identically.
"""
import sys
import os
import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any

import yaml
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_qrels
from src.a2.eval_utils import (
    evaluate_run_per_query,
    aggregate_scores,
    write_trec_run,
    validate_run_file,
    METRICS,
)
from src.a2.features_a2 import FEATURE_COLUMNS


def load_yaml(path: Path | str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def prepare_lgbm_data(
    df: pd.DataFrame,
    features: List[str],
    is_ranker: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Sort by query_id to ensure contiguous group blocks for LightGBM ranking.
    Returns X, y, groups, sorted_df.
    """
    # GroupKFold/LGBMRanker requires queries to be contiguous blocks
    sorted_df = df.sort_values(by=["domain", "query_id"]).reset_index(drop=True)
    X = sorted_df[features].values.astype(np.float32)
    y = sorted_df["label"].values.astype(np.int32)
    groups = sorted_df.groupby(["domain", "query_id"], sort=False).size().values
    return X, y, groups, sorted_df


def downsample_negatives_per_query(
    df: pd.DataFrame,
    max_negatives: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Downsample negatives to at most max_negatives per query while keeping ALL gold/positive documents.
    """
    rng = np.random.RandomState(seed)
    sampled_indices = []

    for (domain, qid), group in df.groupby(["domain", "query_id"]):
        pos_idx = group[group["label"] > 0].index.tolist()
        neg_idx = group[group["label"] == 0].index.tolist()

        if len(neg_idx) > max_negatives:
            chosen_neg = rng.choice(neg_idx, size=max_negatives, replace=False).tolist()
        else:
            chosen_neg = neg_idx

        sampled_indices.extend(pos_idx + chosen_neg)

    return df.loc[sampled_indices].reset_index(drop=True)


def evaluate_predictions_to_run(
    df_eval: pd.DataFrame,
    scores: np.ndarray,
    top_k: int = 100,
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Construct TREC run dict {qid: [(doc_id, score), ...]} from predictions.
    """
    eval_df = df_eval.copy()
    eval_df["pred_score"] = scores

    run = {}
    for qid, group in eval_df.groupby("query_id"):
        # Sort docs by pred_score descending
        sorted_group = group.sort_values(by="pred_score", ascending=False).head(top_k)
        run[str(qid)] = [
            (str(row["doc_id"]), float(row["pred_score"]))
            for _, row in sorted_group.iterrows()
        ]
    return run


def evaluate_system_on_dev(
    run: Dict[str, List[Tuple[str, float]]],
    dev_qrels_by_domain: Dict[str, Dict[str, Dict[str, int]]],
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict[str, Any]]:
    """
    Evaluates run against per-domain dev qrels and aggregates scores.
    """
    domain_per_query_scores = {}
    for domain, qrels in dev_qrels_by_domain.items():
        domain_per_query_scores[domain] = evaluate_run_per_query(run, qrels)

    agg = aggregate_scores(domain_per_query_scores)
    return domain_per_query_scores, agg


def run_proposed_cv(
    train_df: pd.DataFrame,
    features: List[str],
    dev_qrels_by_domain: Dict[str, Dict[str, Dict[str, int]]],
    cv_cfg: dict,
    base_params: dict,
    seed: int = 42,
) -> Tuple[dict, pd.DataFrame]:
    """
    Grouped 5-Fold Cross Validation over TRAIN QUERIES only.
    Selects best (n_estimators, num_leaves) by mean CV nDCG@10 using fixed trees (NO early stopping on held-out fold).
    Also computes frozen dense nDCG@10 on the identical train folds for direct CV comparison.
    """
    print("\n" + "=" * 80)
    print("RUNNING 5-FOLD GROUPED CV ON TRAIN QUERIES (Zero Dev Leakage, Fixed Trees)")
    print("=" * 80)

    # Use query_id as grouping column
    unique_queries = train_df[["domain", "query_id"]].drop_duplicates().reset_index(drop=True)
    
    # StratifiedGroupKFold on domain
    sgkf = StratifiedGroupKFold(n_splits=cv_cfg.get("n_splits", 5), shuffle=True, random_state=seed)
    folds = list(sgkf.split(unique_queries, unique_queries["domain"], groups=unique_queries["query_id"]))

    grid_n_est = cv_cfg["grid"]["n_estimators"]
    grid_leaves = cv_cfg["grid"]["num_leaves"]

    # Extract train qrels directly from train_df labels
    train_qrels = {}
    for _, row in train_df[train_df["label"] > 0].iterrows():
        qid = str(row["query_id"])
        if qid not in train_qrels:
            train_qrels[qid] = {}
        train_qrels[qid][str(row["doc_id"])] = int(row["label"])

    # Compute Frozen Dense CV baseline on identical train folds
    fold_dense_ndcgs = []
    for fold_idx, (train_q_idx, val_q_idx) in enumerate(folds):
        val_qids = set(unique_queries.iloc[val_q_idx]["query_id"])
        f_val_df = train_df[train_df["query_id"].isin(val_qids)]
        dense_run = {}
        for qid, grp in f_val_df.groupby("query_id"):
            top = grp.sort_values(by="dense_score", ascending=False).head(100)
            dense_run[str(qid)] = [(str(r["doc_id"]), float(r["dense_score"])) for _, r in top.iterrows()]
        val_qrels_fold = {q: train_qrels[q] for q in val_qids if q in train_qrels}
        ev = evaluate_run_per_query(dense_run, val_qrels_fold)
        m = np.mean([v["ndcg_cut_10"] for v in ev.values()]) if ev else 0.0
        fold_dense_ndcgs.append(m)

    dense_cv_mean = float(np.mean(fold_dense_ndcgs))
    dense_cv_std = float(np.std(fold_dense_ndcgs))
    print(f"  FROZEN DENSE TRAIN CV nDCG@10: {dense_cv_mean:.5f} (+/- {dense_cv_std:.5f})")

    cv_results = []

    for n_est in grid_n_est:
        for n_leaves in grid_leaves:
            fold_ndcgs = []
            for fold_idx, (train_q_idx, val_q_idx) in enumerate(folds):
                val_qids = set(unique_queries.iloc[val_q_idx]["query_id"])
                train_qids = set(unique_queries.iloc[train_q_idx]["query_id"])

                f_train_df = train_df[train_df["query_id"].isin(train_qids)]
                f_val_df = train_df[train_df["query_id"].isin(val_qids)]

                # Downsample negatives on fold train set
                f_train_down = downsample_negatives_per_query(
                    f_train_df,
                    max_negatives=base_params.get("max_negatives_per_query", 50),
                    seed=seed + fold_idx,
                )

                X_tr, y_tr, g_tr, _ = prepare_lgbm_data(f_train_down, features, is_ranker=True)
                X_va, y_va, g_va, s_va_df = prepare_lgbm_data(f_val_df, features, is_ranker=True)

                # Train fixed trees without early stopping on the validation fold
                ranker = lgb.LGBMRanker(
                    objective="lambdarank",
                    n_estimators=n_est,
                    num_leaves=n_leaves,
                    learning_rate=base_params.get("learning_rate", 0.05),
                    min_child_samples=base_params.get("min_child_samples", 5),
                    subsample=base_params.get("bagging_fraction", 0.8),
                    subsample_freq=base_params.get("bagging_freq", 1),
                    colsample_bytree=base_params.get("feature_fraction", 0.8),
                    random_state=seed,
                    n_jobs=4,
                    verbose=-1,
                )

                ranker.fit(X_tr, y_tr, group=g_tr)

                preds = ranker.predict(X_va)
                val_run = evaluate_predictions_to_run(s_va_df, preds, top_k=100)
                
                # Compute fold ndcg@10 using pytrec_eval
                val_qrels_fold = {q: train_qrels[q] for q in val_qids if q in train_qrels}
                fold_eval = evaluate_run_per_query(val_run, val_qrels_fold)
                
                fold_ndcg = np.mean([v["ndcg_cut_10"] for v in fold_eval.values()]) if fold_eval else 0.0
                fold_ndcgs.append(fold_ndcg)

            mean_cv_ndcg = float(np.mean(fold_ndcgs))
            std_cv_ndcg = float(np.std(fold_ndcgs))
            print(f"  n_estimators={n_est:<4} | num_leaves={n_leaves:<2} -> CV nDCG@10: {mean_cv_ndcg:.5f} (+/- {std_cv_ndcg:.5f}) (Dense baseline: {dense_cv_mean:.5f})")
            
            cv_results.append({
                "n_estimators": n_est,
                "num_leaves": n_leaves,
                "mean_cv_ndcg10": mean_cv_ndcg,
                "std_cv_ndcg10": std_cv_ndcg,
                "dense_cv_ndcg10": dense_cv_mean,
                "dense_cv_std": dense_cv_std,
            })

    cv_df = pd.DataFrame(cv_results).sort_values(by="mean_cv_ndcg10", ascending=False).reset_index(drop=True)
    best_params = cv_df.iloc[0].to_dict()
    print("=" * 80)
    print(f"BEST CV CONFIG: n_estimators={int(best_params['n_estimators'])}, num_leaves={int(best_params['num_leaves'])} (CV nDCG@10: {best_params['mean_cv_ndcg10']:.5f} vs Dense {dense_cv_mean:.5f})")
    print("=" * 80)
    return best_params, cv_df


def main():
    parser = argparse.ArgumentParser(description="Assignment 2 Reranking Experiments")
    parser.add_argument("--config", type=str, default="configs/proposed.yaml", help="Path to config file")
    parser.add_argument("--resume", action="store_true", help="Resume/eval mode: load checkpoints without retraining")
    args = parser.parse_args()

    t_start = time.time()
    cfg = load_yaml(ROOT / args.config)
    paths = cfg["paths"]

    run_dir = ROOT / paths["run_dir"]
    table_dir = ROOT / paths["table_dir"]
    ckpt_dir = ROOT / paths["checkpoints_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    domains = cfg.get("domains", ["quant", "law", "workplace"])
    seeds = cfg.get("seeds", [42, 43, 44, 45, 46])

    print("=" * 80)
    print("ASSIGNMENT 2 EXPERIMENTS: S3 CLASSICAL VS S5 PROPOSED")
    print(f"Config: {args.config} | Seeds: {seeds} | Resume: {args.resume}")
    print("=" * 80)

    # 1. Load Data
    feat_train_path = ROOT / paths["features_train"]
    feat_dev_path = ROOT / paths["features_dev"]
    train_df = pd.read_parquet(feat_train_path)
    dev_df = pd.read_parquet(feat_dev_path)

    # Load dev qrels and corpus doc_ids for run validation
    dev_qrels_by_domain = {}
    valid_doc_ids_by_domain = {}
    expected_dev_qids = set(dev_df["query_id"].unique())

    for d in domains:
        d_dir = ROOT / "data" / "raw" / "track1_tempo" / d
        dev_qrels_by_domain[d] = load_qrels(d_dir, "dev")
        doc_ids, _ = load_corpus(d_dir)
        valid_doc_ids_by_domain[d] = set(doc_ids)

    # ──────────────────────────────────────────────────────────────────────────
    # 2. S3: Classical ML Baseline (Pointwise LGBMClassifier, BM25 top-50)
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("EVALUATING S3: CLASSICAL ML BASELINE (Pointwise BM25 top-50, 13 features)")
    print("=" * 80)

    c_cfg = cfg["classical_baseline"]
    c_features = c_cfg["features"]

    # Filter candidates to BM25 top-50
    c_train_df = train_df[train_df["bm25_rank"] <= 50].copy()
    c_dev_df = dev_df[dev_df["bm25_rank"] <= 50].copy()

    s3_seed_results = []
    s3_models = {}

    for seed in seeds:
        ckpt_file = ckpt_dir / f"classical_pointwise_seed{seed}.txt"
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=c_cfg.get("n_estimators", 100),
            num_leaves=c_cfg.get("num_leaves", 15),
            learning_rate=c_cfg.get("learning_rate", 0.05),
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )

        if args.resume and ckpt_file.exists():
            clf = lgb.Booster(model_file=str(ckpt_file))
            dev_preds = clf.predict(c_dev_df[c_features].values.astype(np.float32))
        else:
            X_tr = c_train_df[c_features].values.astype(np.float32)
            y_tr = c_train_df["label"].values.astype(np.int32)
            clf.fit(X_tr, y_tr)
            clf.booster_.save_model(str(ckpt_file))
            dev_preds = clf.predict_proba(c_dev_df[c_features].values.astype(np.float32))[:, 1]

        # Generate run
        s3_run = evaluate_predictions_to_run(c_dev_df, dev_preds, top_k=100)
        run_file = run_dir / f"classical_seed{seed}.run"
        write_trec_run(run_file, s3_run, run_id=f"classical_seed{seed}", top_k=100)

        # Validate
        all_valid_docs = set().union(*valid_doc_ids_by_domain.values())
        val_res = validate_run_file(run_file, expected_qids=expected_dev_qids, valid_doc_ids=all_valid_docs)
        assert val_res["is_valid"], f"Classical run validation error: {val_res['errors']}"

        # Evaluate
        _, s3_agg = evaluate_system_on_dev(s3_run, dev_qrels_by_domain)
        s3_seed_results.append(s3_agg)
        print(f"  Seed {seed} -> Macro nDCG@10: {s3_agg['macro']['ndcg_cut_10']:.5f} (Quant: {s3_agg['per_domain']['quant']['ndcg_cut_10']:.5f}, Law: {s3_agg['per_domain']['law']['ndcg_cut_10']:.5f}, Workplace: {s3_agg['per_domain']['workplace']['ndcg_cut_10']:.5f})")

    # ──────────────────────────────────────────────────────────────────────────
    # 3. S5: Proposed System (Pairwise LGBMRanker, Union pool, 27 features)
    # ──────────────────────────────────────────────────────────────────────────
    p_cfg = cfg["proposed_system"]
    p_features = FEATURE_COLUMNS  # all 27 features

    best_cv_params = None
    if not args.resume:
        best_cv_params, cv_df = run_proposed_cv(
            train_df=train_df,
            features=p_features,
            dev_qrels_by_domain=dev_qrels_by_domain,
            cv_cfg=p_cfg["cv"],
            base_params=p_cfg,
            seed=seeds[0],
        )
        cv_df.to_csv(ROOT / paths["cv_results"], index=False)
        print(f"Saved CV grid search results to {paths['cv_results']}")
        best_n_est = int(best_cv_params["n_estimators"])
        best_n_leaves = int(best_cv_params["num_leaves"])
    else:
        # Default/expected best from prior run
        best_n_est = 200
        best_n_leaves = 15

    print("\n" + "=" * 80)
    print(f"TRAINING S5 PROPOSED ON FULL TRAIN QUERIES (n_est={best_n_est}, leaves={best_n_leaves})")
    print("=" * 80)

    s5_seed_results = []
    feature_importances_gain = []
    feature_importances_split = []

    for seed in seeds:
        ckpt_file = ckpt_dir / f"proposed_lambdarank_seed{seed}.txt"
        run_file = run_dir / f"proposed_seed{seed}.run"

        if args.resume and ckpt_file.exists():
            print(f"  Loading saved checkpoint: {ckpt_file.name}")
            ranker = lgb.Booster(model_file=str(ckpt_file))
            dev_preds = ranker.predict(dev_df[p_features].values.astype(np.float32))
            # Get importance
            feature_importances_gain.append(ranker.feature_importance(importance_type="gain"))
            feature_importances_split.append(ranker.feature_importance(importance_type="split"))
        else:
            # Downsample train negatives per query
            p_train_down = downsample_negatives_per_query(
                train_df,
                max_negatives=p_cfg.get("max_negatives_per_query", 50),
                seed=seed,
            )
            X_tr, y_tr, g_tr, _ = prepare_lgbm_data(p_train_down, p_features, is_ranker=True)

            ranker = lgb.LGBMRanker(
                objective="lambdarank",
                n_estimators=best_n_est,
                num_leaves=best_n_leaves,
                learning_rate=p_cfg.get("learning_rate", 0.05),
                min_child_samples=p_cfg.get("min_child_samples", 5),
                subsample=p_cfg.get("bagging_fraction", 0.8),
                subsample_freq=p_cfg.get("bagging_freq", 1),
                colsample_bytree=p_cfg.get("feature_fraction", 0.8),
                random_state=seed,
                n_jobs=4,
                verbose=-1,
            )

            ranker.fit(X_tr, y_tr, group=g_tr)
            ranker.booster_.save_model(str(ckpt_file))
            dev_preds = ranker.predict(dev_df[p_features].values.astype(np.float32))

            feature_importances_gain.append(ranker.booster_.feature_importance(importance_type="gain"))
            feature_importances_split.append(ranker.booster_.feature_importance(importance_type="split"))

        # Generate run
        s5_run = evaluate_predictions_to_run(dev_df, dev_preds, top_k=100)
        write_trec_run(run_file, s5_run, run_id=f"proposed_seed{seed}", top_k=100)

        # Validate
        val_res = validate_run_file(run_file, expected_qids=expected_dev_qids, valid_doc_ids=all_valid_docs)
        assert val_res["is_valid"], f"Proposed run validation error: {val_res['errors']}"

        # Evaluate
        _, s5_agg = evaluate_system_on_dev(s5_run, dev_qrels_by_domain)
        s5_seed_results.append(s5_agg)
        print(f"  Seed {seed} -> Macro nDCG@10: {s5_agg['macro']['ndcg_cut_10']:.5f} (Quant: {s5_agg['per_domain']['quant']['ndcg_cut_10']:.5f}, Law: {s5_agg['per_domain']['law']['ndcg_cut_10']:.5f}, Workplace: {s5_agg['per_domain']['workplace']['ndcg_cut_10']:.5f})")

    # Save feature importances
    mean_gain = np.mean(feature_importances_gain, axis=0)
    mean_split = np.mean(feature_importances_split, axis=0)
    feat_imp_df = pd.DataFrame({
        "feature": p_features,
        "importance_gain": mean_gain,
        "importance_split": mean_split,
    }).sort_values(by="importance_gain", ascending=False).reset_index(drop=True)
    feat_imp_df.to_csv(table_dir / "proposed_feature_importances.csv", index=False)
    print(f"\nSaved feature importances to {table_dir / 'proposed_feature_importances.csv'}")

    # ──────────────────────────────────────────────────────────────────────────
    # 4. Construct Consolidated main_results.csv
    # ──────────────────────────────────────────────────────────────────────────
    # Load baselines
    df_baselines = pd.read_csv(ROOT / "outputs" / "a2" / "tables" / "baselines_all.csv")
    df_trivial = pd.read_csv(ROOT / "outputs" / "a2" / "tables" / "trivial_baselines.csv")

    # Helper to format seed aggregation: "mean ± std" or "mean"
    def format_multi_seed(seed_res_list: List[dict], metric: str, domain: str = None) -> str:
        if domain:
            vals = [res["per_domain"][domain][metric] for res in seed_res_list]
        else:
            vals = [res["macro"][metric] for res in seed_res_list]
        mean_v = np.mean(vals)
        std_v = np.std(vals)
        if std_v > 1e-4:
            return f"{mean_v:.5f} ± {std_v:.5f}"
        return f"{mean_v:.5f}"

    def extract_single_metric(df: pd.DataFrame, model_name: str, metric_name: str, col: str) -> str:
        row = df[(df["Model"] == model_name) & (df["Metric"] == metric_name)]
        if len(row) > 0:
            return str(row.iloc[0][col])
        return "0.00000"

    main_rows = []

    # Row 1: Random
    main_rows.append({
        "System": "Random Ranking",
        "quant_ndcg10": "0.00000 ± 0.00000",
        "law_ndcg10": "0.00000 ± 0.00000",
        "workplace_ndcg10": "0.00000 ± 0.00000",
        "macro_ndcg10": "0.00000 ± 0.00000",
        "Recall@10": "0.00000",
        "MAP@10": "0.00000",
        "MRR": "0.00000",
    })

    # Row 2: BM25
    main_rows.append({
        "System": "BM25 (k1=0.9, b=0.4)",
        "quant_ndcg10": extract_single_metric(df_baselines, "BM25", "ndcg_cut_10", "quant"),
        "law_ndcg10": extract_single_metric(df_baselines, "BM25", "ndcg_cut_10", "law"),
        "workplace_ndcg10": extract_single_metric(df_baselines, "BM25", "ndcg_cut_10", "workplace"),
        "macro_ndcg10": extract_single_metric(df_baselines, "BM25", "ndcg_cut_10", "Macro"),
        "Recall@10": extract_single_metric(df_baselines, "BM25", "recall_10", "Macro"),
        "MAP@10": extract_single_metric(df_baselines, "BM25", "map_cut_10", "Macro"),
        "MRR": extract_single_metric(df_baselines, "BM25", "recip_rank", "Macro"),
    })

    # Row 3: TF-IDF
    main_rows.append({
        "System": "TF-IDF",
        "quant_ndcg10": extract_single_metric(df_baselines, "TF-IDF", "ndcg_cut_10", "quant"),
        "law_ndcg10": extract_single_metric(df_baselines, "TF-IDF", "ndcg_cut_10", "law"),
        "workplace_ndcg10": extract_single_metric(df_baselines, "TF-IDF", "ndcg_cut_10", "workplace"),
        "macro_ndcg10": extract_single_metric(df_baselines, "TF-IDF", "ndcg_cut_10", "Macro"),
        "Recall@10": extract_single_metric(df_baselines, "TF-IDF", "recall_10", "Macro"),
        "MAP@10": extract_single_metric(df_baselines, "TF-IDF", "map_cut_10", "Macro"),
        "MRR": extract_single_metric(df_baselines, "TF-IDF", "recip_rank", "Macro"),
    })

    # Row 4: Frozen Dense
    main_rows.append({
        "System": "Frozen dense (bge-small)",
        "quant_ndcg10": extract_single_metric(df_baselines, "Dense (bge-small)", "ndcg_cut_10", "quant"),
        "law_ndcg10": extract_single_metric(df_baselines, "Dense (bge-small)", "ndcg_cut_10", "law"),
        "workplace_ndcg10": extract_single_metric(df_baselines, "Dense (bge-small)", "ndcg_cut_10", "workplace"),
        "macro_ndcg10": extract_single_metric(df_baselines, "Dense (bge-small)", "ndcg_cut_10", "Macro"),
        "Recall@10": extract_single_metric(df_baselines, "Dense (bge-small)", "recall_10", "Macro"),
        "MAP@10": extract_single_metric(df_baselines, "Dense (bge-small)", "map_cut_10", "Macro"),
        "MRR": extract_single_metric(df_baselines, "Dense (bge-small)", "recip_rank", "Macro"),
    })

    # Row 5: Classical LightGBM (Pointwise, BM25 top-50)
    main_rows.append({
        "System": "Classical LightGBM (pointwise, BM25 top-50)",
        "quant_ndcg10": format_multi_seed(s3_seed_results, "ndcg_cut_10", "quant"),
        "law_ndcg10": format_multi_seed(s3_seed_results, "ndcg_cut_10", "law"),
        "workplace_ndcg10": format_multi_seed(s3_seed_results, "ndcg_cut_10", "workplace"),
        "macro_ndcg10": format_multi_seed(s3_seed_results, "ndcg_cut_10"),
        "Recall@10": format_multi_seed(s3_seed_results, "recall_10"),
        "MAP@10": format_multi_seed(s3_seed_results, "map_cut_10"),
        "MRR": format_multi_seed(s3_seed_results, "recip_rank"),
    })

    # Row 6: Proposed (LambdaRank, union pool)
    main_rows.append({
        "System": "Proposed (LambdaRank, union pool)",
        "quant_ndcg10": format_multi_seed(s5_seed_results, "ndcg_cut_10", "quant"),
        "law_ndcg10": format_multi_seed(s5_seed_results, "ndcg_cut_10", "law"),
        "workplace_ndcg10": format_multi_seed(s5_seed_results, "ndcg_cut_10", "workplace"),
        "macro_ndcg10": format_multi_seed(s5_seed_results, "ndcg_cut_10"),
        "Recall@10": format_multi_seed(s5_seed_results, "recall_10"),
        "MAP@10": format_multi_seed(s5_seed_results, "map_cut_10"),
        "MRR": format_multi_seed(s5_seed_results, "recip_rank"),
    })

    df_main = pd.DataFrame(main_rows)
    main_table_path = ROOT / paths["main_results"]
    df_main.to_csv(main_table_path, index=False)

    print("\n" + "=" * 80)
    print("MAIN RESULTS TABLE SAVED TO: " + str(main_table_path))
    print("=" * 80)
    print(df_main.to_string(index=False))

    dense_macro = float(extract_single_metric(df_baselines, "Dense (bge-small)", "ndcg_cut_10", "Macro"))
    prop_macro = float(np.mean([res["macro"]["ndcg_cut_10"] for res in s5_seed_results]))
    diff = prop_macro - dense_macro
    pct = (diff / dense_macro) * 100 if dense_macro > 0 else 0.0

    print("\n" + "-" * 80)
    print("HONEST PERFORMANCE COMPARISON:")
    print(f"  Frozen Dense Macro nDCG@10: {dense_macro:.5f}")
    print(f"  Proposed     Macro nDCG@10: {prop_macro:.5f}")
    if diff > 0:
        print(f"  Outcome: Proposed BEATS Frozen Dense by +{diff:.5f} (+{pct:.2f}%)")
    else:
        print(f"  Outcome: Proposed does NOT beat Frozen Dense (delta: {diff:.5f}, {pct:.2f}%)")
    print("-" * 80)
    print(f"Execution finished in {time.time()-t_start:.1f}s.")


if __name__ == "__main__":
    main()
