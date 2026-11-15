"""
src/a2/pipeline.py
End-to-end experimental execution pipeline for Assignment 2.
Strictly adheres to Rules 1-7.
"""
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .utils import load_config, set_seeds, setup_logger
from .temporal_utils import compute_temporal_features
from .candidate_pool import build_hybrid_candidate_pool
from .feature_extractor import FeatureExtractor, FEATURE_NAMES
from .ltr_ranker import LambdaMARTRanker
from .evaluate_a2 import (
    evaluate_retrieval_run,
    write_trec_run_file,
    read_trec_run_file,
)

# Reference root
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data_utils import load_corpus, load_queries_1a, load_qrels


def run_pipeline(config_path: str = "configs/a2_default.yaml") -> Dict[str, Any]:
    """Execute end-to-end Assignment 2 experiments."""
    t_start = time.time()
    cfg = load_config(config_path)

    # 1. Seeds & Logging
    seed = cfg.get("seed", 42)
    set_seeds(seed)

    paths_cfg = cfg["paths"]
    log_dir = ROOT / paths_cfg["log_dir"]
    run_dir = ROOT / paths_cfg["run_dir"]
    table_dir = ROOT / paths_cfg["table_dir"]
    fig_dir = ROOT / paths_cfg["figure_dir"]
    model_dir = ROOT / paths_cfg["model_dir"]

    for d in [log_dir, run_dir, table_dir, fig_dir, model_dir]:
        d.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("A2_Pipeline", log_dir / "a2_experiment.log")
    logger.info("=" * 80)
    logger.info("STARTING ASSIGNMENT 2 EXPERIMENTAL PIPELINE")
    logger.info(f"Loaded config from: {config_path}")
    logger.info(f"Seed: {seed} | Domains: {cfg['domains']}")
    logger.info("=" * 80)

    domains = cfg["domains"]
    data_root = ROOT / paths_cfg["data_root"]

    # Storage for consolidated metrics
    # Format: {model_name: {domain: {metric_name: value}}}
    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    feature_importances_by_domain: Dict[str, Dict[str, float]] = {}
    oracle_recalls: Dict[str, Dict[str, float]] = {}
    per_query_records: List[Dict[str, Any]] = []

    models_to_evaluate = [
        "BM25",
        "TF-IDF",
        "Dense (bge-small)",
        "Naive RRF (BM25+Dense)",
        "LambdaMART (Hybrid)",
        "LambdaMART + Temporal Proximity",
        "Ablation (No-Temporal)",
        "Ablation (No-Dense)",
    ]
    for m in models_to_evaluate:
        all_results[m] = {}

    # Define non-temporal and non-dense feature subsets for ablations
    temp_feature_set = {
        "year_overlap_count", "year_overlap_frac", "min_year_gap",
        "temporal_exp_decay", "has_query_year", "has_doc_year",
        "has_query_date", "has_doc_date", "has_query_cue",
        "has_doc_cue", "both_have_cue"
    }
    dense_feature_set = {"dense_score", "dense_rank_recip"}

    non_temp_indices = [i for i, f in enumerate(FEATURE_NAMES) if f not in temp_feature_set]
    non_temp_names = [FEATURE_NAMES[i] for i in non_temp_indices]

    non_dense_indices = [i for i, f in enumerate(FEATURE_NAMES) if f not in dense_feature_set]
    non_dense_names = [FEATURE_NAMES[i] for i in non_dense_indices]

    # Iterate over domains
    for domain in domains:
        logger.info(f"\n{'#'*60}\nPROCESSING DOMAIN: {domain.upper()}\n{'#'*60}")
        d_dir = data_root / domain

        # Load Corpus
        t0 = time.time()
        doc_ids, doc_texts = load_corpus(d_dir)
        logger.info(f"Corpus loaded: {len(doc_ids):,} documents in {time.time()-t0:.2f}s")

        # Load Queries and Qrels
        train_queries = load_queries_1a(d_dir, "train")
        dev_queries = load_queries_1a(d_dir, "dev")
        train_qrels = load_qrels(d_dir, "train")
        dev_qrels = load_qrels(d_dir, "dev")
        logger.info(f"Queries: {len(train_queries)} train, {len(dev_queries)} dev")

        # Load Existing Stage-1 Runs
        # BM25
        bm25_train_path = ROOT / "outputs" / "runs" / f"bm25_official_{domain}_train.trec"
        bm25_dev_path = ROOT / "outputs" / "runs" / f"bm25_official_{domain}_dev.trec"
        bm25_train_run = read_trec_run_file(bm25_train_path)
        bm25_dev_run = read_trec_run_file(bm25_dev_path)

        # Dense
        dense_train_path = ROOT / "outputs" / "runs" / f"dense_{domain}_train.trec"
        dense_dev_path = ROOT / "outputs" / "runs" / f"dense_{domain}_dev.trec"
        dense_train_run = read_trec_run_file(dense_train_path)
        dense_dev_run = read_trec_run_file(dense_dev_path)

        # TF-IDF
        tfidf_dev_path = ROOT / "outputs" / "runs" / f"tfidf_{domain}_dev.trec"
        tfidf_dev_run = read_trec_run_file(tfidf_dev_path) if tfidf_dev_path.exists() else {}

        # ── Evaluate Baselines on Dev ─────────────────────────────────────────
        logger.info("Evaluating first-stage baselines on Dev...")
        # 1. BM25
        bm25_eval = evaluate_retrieval_run(bm25_dev_run, dev_qrels, run_id=f"bm25_{domain}")
        all_results["BM25"][domain] = bm25_eval
        # Save TREC run to A2 folder
        write_trec_run_file(run_dir / f"baseline_bm25_{domain}_dev.trec", bm25_dev_run, run_id=f"bm25_{domain}")

        # 2. Dense
        dense_eval = evaluate_retrieval_run(dense_dev_run, dev_qrels, run_id=f"dense_{domain}")
        all_results["Dense (bge-small)"][domain] = dense_eval
        write_trec_run_file(run_dir / f"baseline_dense_{domain}_dev.trec", dense_dev_run, run_id=f"dense_{domain}")

        # 3. TF-IDF
        if tfidf_dev_run:
            tfidf_eval = evaluate_retrieval_run(tfidf_dev_run, dev_qrels, run_id=f"tfidf_{domain}")
            all_results["TF-IDF"][domain] = tfidf_eval
            write_trec_run_file(run_dir / f"baseline_tfidf_{domain}_dev.trec", tfidf_dev_run, run_id=f"tfidf_{domain}")

        # 4. Naive RRF
        k_rrf = 60
        rrf_dev_run = {}
        for qid in dev_qrels.keys():
            d_list = [d for d, _ in dense_dev_run.get(qid, [])]
            b_list = [d for d, _ in bm25_dev_run.get(qid, [])]
            scores = {}
            for i, d in enumerate(d_list):
                scores[d] = scores.get(d, 0.0) + 1.0 / (k_rrf + i + 1)
            for i, d in enumerate(b_list):
                scores[d] = scores.get(d, 0.0) + 1.0 / (k_rrf + i + 1)
            rrf_dev_run[qid] = sorted(scores.items(), key=lambda x: -x[1])[:100]

        rrf_eval = evaluate_retrieval_run(rrf_dev_run, dev_qrels, run_id=f"rrf_{domain}")
        all_results["Naive RRF (BM25+Dense)"][domain] = rrf_eval
        write_trec_run_file(run_dir / f"baseline_rrf_{domain}_dev.trec", rrf_dev_run, run_id=f"rrf_{domain}")

        logger.info(f"  [BM25]        nDCG@10: {bm25_eval['ndcg_cut_10']:.4f} | Recall@10: {bm25_eval['recall_10']:.4f}")
        logger.info(f"  [Dense]       nDCG@10: {dense_eval['ndcg_cut_10']:.4f} | Recall@10: {dense_eval['recall_10']:.4f}")
        logger.info(f"  [Naive RRF]   nDCG@10: {rrf_eval['ndcg_cut_10']:.4f} | Recall@10: {rrf_eval['recall_10']:.4f}")

        # ── Build Hybrid Candidate Pool (Proposed Stage 1) ───────────────────
        c_cfg = cfg["retrieval"]["candidate_pool"]
        dense_k = c_cfg.get("dense_k", 60)
        bm25_k = c_cfg.get("bm25_k", 60)
        max_cands = c_cfg.get("max_candidates", 100)

        train_pool = build_hybrid_candidate_pool(dense_train_run, bm25_train_run, dense_k, bm25_k, max_cands)
        dev_pool = build_hybrid_candidate_pool(dense_dev_run, bm25_dev_run, dense_k, bm25_k, max_cands)

        # Calculate Oracle Recall for Dev Pool
        total_rel_dev = sum(len(docs) for docs in dev_qrels.values())
        found_bm25 = sum(len(set(d for d, _ in bm25_dev_run.get(q, [])[:bm25_k]) & dev_qrels[q]) for q in dev_qrels)
        found_dense = sum(len(set(d for d, _ in dense_dev_run.get(q, [])[:dense_k]) & dev_qrels[q]) for q in dev_qrels)
        found_pool = sum(len(set(c["doc_id"] for c in dev_pool.get(q, [])) & dev_qrels[q]) for q in dev_qrels)

        oracle_recalls[domain] = {
            "total_relevant": total_rel_dev,
            "bm25_recall": round(found_bm25 / total_rel_dev, 4) if total_rel_dev else 0.0,
            "dense_recall": round(found_dense / total_rel_dev, 4) if total_rel_dev else 0.0,
            "hybrid_pool_recall": round(found_pool / total_rel_dev, 4) if total_rel_dev else 0.0,
        }
        logger.info(f"Candidate Pool Oracle Recall: BM25={found_bm25}/{total_rel_dev} ({oracle_recalls[domain]['bm25_recall']:.2%}), "
                    f"Dense={found_dense}/{total_rel_dev} ({oracle_recalls[domain]['dense_recall']:.2%}), "
                    f"HybridPool={found_pool}/{total_rel_dev} ({oracle_recalls[domain]['hybrid_pool_recall']:.2%})")

        # ── Feature Extraction (Proposed Stage 2) ─────────────────────────────
        logger.info("Extracting features (fitting TF-IDF on corpus only)...")
        fe = FeatureExtractor(doc_ids, doc_texts)
        X_train, y_train, groups_train, pairs_train = fe.extract_features_for_candidates(train_queries, train_pool, train_qrels)
        X_dev, y_dev, groups_dev, pairs_dev = fe.extract_features_for_candidates(dev_queries, dev_pool, dev_qrels)
        logger.info(f"Feature matrix: Train {X_train.shape}, Dev {X_dev.shape} (N_features={len(FEATURE_NAMES)})")

        # ── Supervised LambdaMART Reranker (Proposed Stage 3) ─────────────────
        r_cfg = cfg["reranker"]
        ranker = LambdaMARTRanker(
            n_estimators=r_cfg.get("n_estimators", 150),
            learning_rate=r_cfg.get("learning_rate", 0.05),
            num_leaves=r_cfg.get("num_leaves", 15),
            max_depth=r_cfg.get("max_depth", 4),
            min_child_samples=r_cfg.get("min_child_samples", 5),
            subsample=r_cfg.get("subsample", 0.85),
            colsample_bytree=r_cfg.get("colsample_bytree", 0.85),
            seed=seed,
        )

        cv_info = ranker.fit_with_cv(
            X_train, y_train, groups_train, pairs_train,
            train_qrels, FEATURE_NAMES, n_folds=r_cfg.get("n_folds", 4)
        )
        logger.info(f"LambdaMART GroupKFold Train CV nDCG@10: {cv_info['cv_mean_ndcg10']:.4f} across {cv_info['n_folds']} folds")

        # Save fitted model
        ranker.save(model_dir / f"lambdamart_{domain}.pkl")

        # Feature Importances
        feat_imp = ranker.get_feature_importances()
        feature_importances_by_domain[domain] = feat_imp
        top_3 = list(feat_imp.items())[:3]
        logger.info(f"Top 3 Features: {', '.join([f'{k}: {v:.1%}' for k, v in top_3])}")

        # Predict on Dev (Hybrid LambdaMART)
        dev_ranked_run = ranker.predict_and_rank(X_dev, pairs_dev, temporal_penalty_enabled=False)
        lambdamart_eval = evaluate_retrieval_run(dev_ranked_run, dev_qrels, run_id=f"lambdamart_{domain}")
        all_results["LambdaMART (Hybrid)"][domain] = lambdamart_eval
        write_trec_run_file(run_dir / f"proposed_lambdamart_hybrid_{domain}_dev.trec", dev_ranked_run, run_id=f"lambdamart_{domain}")
        logger.info(f"  [LambdaMART (Hybrid)] nDCG@10: {lambdamart_eval['ndcg_cut_10']:.4f} | Recall@10: {lambdamart_eval['recall_10']:.4f}")

        # Predict on Dev with Temporal Proximity Penalty (Proposed Variant)
        t_penalty = cfg.get("temporal_postprocess", {}).get("penalty_per_year_gap", 0.05)
        dev_ranked_temp_run = ranker.predict_and_rank(X_dev, pairs_dev, temporal_penalty_enabled=True, penalty_per_year_gap=t_penalty)
        temp_eval = evaluate_retrieval_run(dev_ranked_temp_run, dev_qrels, run_id=f"lambdamart_temporal_{domain}")
        all_results["LambdaMART + Temporal Proximity"][domain] = temp_eval
        write_trec_run_file(run_dir / f"proposed_lambdamart_temporal_{domain}_dev.trec", dev_ranked_temp_run, run_id=f"lambdamart_temporal_{domain}")
        logger.info(f"  [LambdaMART + Temp]   nDCG@10: {temp_eval['ndcg_cut_10']:.4f} | Recall@10: {temp_eval['recall_10']:.4f}")

        # ── Ablation 1: No-Temporal Features ─────────────────────────────────
        X_train_notemp = X_train[:, non_temp_indices]
        X_dev_notemp = X_dev[:, non_temp_indices]
        ranker_notemp = LambdaMARTRanker(
            n_estimators=r_cfg.get("n_estimators", 150),
            learning_rate=r_cfg.get("learning_rate", 0.05),
            num_leaves=r_cfg.get("num_leaves", 15),
            max_depth=r_cfg.get("max_depth", 4),
            min_child_samples=r_cfg.get("min_child_samples", 5),
            seed=seed,
        )
        ranker_notemp.fit_with_cv(
            X_train_notemp, y_train, groups_train, pairs_train,
            train_qrels, non_temp_names, n_folds=r_cfg.get("n_folds", 4)
        )
        notemp_run = ranker_notemp.predict_and_rank(X_dev_notemp, pairs_dev, temporal_penalty_enabled=False)
        notemp_eval = evaluate_retrieval_run(notemp_run, dev_qrels, run_id=f"ablation_notemp_{domain}")
        all_results["Ablation (No-Temporal)"][domain] = notemp_eval
        write_trec_run_file(run_dir / f"ablation_notemp_{domain}_dev.trec", notemp_run, run_id=f"ablation_notemp_{domain}")
        logger.info(f"  [Ablation No-Temp]    nDCG@10: {notemp_eval['ndcg_cut_10']:.4f}")

        # ── Ablation 2: No-Dense Features ─────────────────────────────────────
        X_train_nodense = X_train[:, non_dense_indices]
        X_dev_nodense = X_dev[:, non_dense_indices]
        ranker_nodense = LambdaMARTRanker(
            n_estimators=r_cfg.get("n_estimators", 150),
            learning_rate=r_cfg.get("learning_rate", 0.05),
            num_leaves=r_cfg.get("num_leaves", 15),
            max_depth=r_cfg.get("max_depth", 4),
            min_child_samples=r_cfg.get("min_child_samples", 5),
            seed=seed,
        )
        ranker_nodense.fit_with_cv(
            X_train_nodense, y_train, groups_train, pairs_train,
            train_qrels, non_dense_names, n_folds=r_cfg.get("n_folds", 4)
        )
        nodense_run = ranker_nodense.predict_and_rank(X_dev_nodense, pairs_dev, temporal_penalty_enabled=False)
        nodense_eval = evaluate_retrieval_run(nodense_run, dev_qrels, run_id=f"ablation_nodense_{domain}")
        all_results["Ablation (No-Dense)"][domain] = nodense_eval
        write_trec_run_file(run_dir / f"ablation_nodense_{domain}_dev.trec", nodense_run, run_id=f"ablation_nodense_{domain}")
        logger.info(f"  [Ablation No-Dense]   nDCG@10: {nodense_eval['ndcg_cut_10']:.4f}")

        # Collect per-query scores for granular analysis
        for qid in dev_qrels.keys():
            per_query_records.append({
                "domain": domain,
                "query_id": qid,
                "bm25_ndcg10": bm25_eval["per_query"].get(qid, {}).get("ndcg_cut_10", 0.0),
                "dense_ndcg10": dense_eval["per_query"].get(qid, {}).get("ndcg_cut_10", 0.0),
                "rrf_ndcg10": rrf_eval["per_query"].get(qid, {}).get("ndcg_cut_10", 0.0),
                "lambdamart_ndcg10": lambdamart_eval["per_query"].get(qid, {}).get("ndcg_cut_10", 0.0),
                "temp_lambdamart_ndcg10": temp_eval["per_query"].get(qid, {}).get("ndcg_cut_10", 0.0),
                "gain_over_dense": lambdamart_eval["per_query"].get(qid, {}).get("ndcg_cut_10", 0.0) - dense_eval["per_query"].get(qid, {}).get("ndcg_cut_10", 0.0),
            })

    # ══════════════════════════════════════════════════════════════════════════
    # CONSOLIDATED RESULTS & MACRO AVERAGES
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 80)
    logger.info("FINAL CONSOLIDATED RESULTS (DEV SPLIT)")
    logger.info("=" * 80)

    # Main nDCG@10 Table
    main_rows = []
    for model in models_to_evaluate:
        row = {"Model": model}
        domain_vals = []
        for d in domains:
            val = all_results[model].get(d, {}).get("ndcg_cut_10", 0.0)
            row[d] = round(val, 5)
            domain_vals.append(val)
        row["Macro nDCG@10"] = round(sum(domain_vals) / len(domain_vals), 5) if domain_vals else 0.0
        main_rows.append(row)

    df_main = pd.DataFrame(main_rows)
    df_main.to_csv(table_dir / "main_results_ndcg10.csv", index=False)
    logger.info("\n" + df_main.to_string(index=False))

    # All Metrics Breakdown Table (nDCG@10, MAP@10, Recall@10, MRR)
    metric_rows = []
    for model in models_to_evaluate:
        for metric_name in ["ndcg_cut_10", "map_cut_10", "recall_10", "recip_rank"]:
            row = {"Model": model, "Metric": metric_name}
            domain_vals = []
            for d in domains:
                v = all_results[model].get(d, {}).get(metric_name, 0.0)
                row[d] = round(v, 5)
                domain_vals.append(v)
            row["Macro"] = round(sum(domain_vals) / len(domain_vals), 5) if domain_vals else 0.0
            metric_rows.append(row)

    df_all_metrics = pd.DataFrame(metric_rows)
    df_all_metrics.to_csv(table_dir / "all_metrics_breakdown.csv", index=False)

    # Oracle Recalls Table
    oracle_rows = []
    for d in domains:
        rec = oracle_recalls[d]
        oracle_rows.append({
            "Domain": d,
            "Total Relevant Docs": rec["total_relevant"],
            "BM25@60 Recall": rec["bm25_recall"],
            "Dense@60 Recall": rec["dense_recall"],
            "Hybrid Pool@100 Recall": rec["hybrid_pool_recall"],
            "Pool Gain over Dense": round(rec["hybrid_pool_recall"] - rec["dense_recall"], 4),
        })
    df_oracle = pd.DataFrame(oracle_rows)
    df_oracle.to_csv(table_dir / "candidate_pool_oracle_recall.csv", index=False)

    # Feature Importances Table
    df_feat = pd.DataFrame(feature_importances_by_domain)
    df_feat["Macro Gain"] = df_feat.mean(axis=1)
    df_feat = df_feat.sort_values(by="Macro Gain", ascending=False).reset_index()
    df_feat.rename(columns={"index": "Feature"}, inplace=True)
    df_feat.to_csv(table_dir / "feature_importances.csv", index=False)

    # Ablation Study Table
    full_macro = df_main.loc[df_main["Model"] == "LambdaMART (Hybrid)", "Macro nDCG@10"].values[0]
    notemp_macro = df_main.loc[df_main["Model"] == "Ablation (No-Temporal)", "Macro nDCG@10"].values[0]
    nodense_macro = df_main.loc[df_main["Model"] == "Ablation (No-Dense)", "Macro nDCG@10"].values[0]
    bm25_macro = df_main.loc[df_main["Model"] == "BM25", "Macro nDCG@10"].values[0]
    dense_macro = df_main.loc[df_main["Model"] == "Dense (bge-small)", "Macro nDCG@10"].values[0]

    ablation_rows = [
        {"Configuration": "Full Proposed LambdaMART (Hybrid + Temporal)", "Macro nDCG@10": full_macro, "Delta vs Full": 0.0},
        {"Configuration": "- w/o Temporal Features (Dense + Lexical only)", "Macro nDCG@10": notemp_macro, "Delta vs Full": round(notemp_macro - full_macro, 5)},
        {"Configuration": "- w/o Dense Features (Lexical + Temporal only)", "Macro nDCG@10": nodense_macro, "Delta vs Full": round(nodense_macro - full_macro, 5)},
        {"Configuration": "Baseline: Frozen Dense (BGE-small)", "Macro nDCG@10": dense_macro, "Delta vs Full": round(dense_macro - full_macro, 5)},
        {"Configuration": "Baseline: BM25 (Official Baseline)", "Macro nDCG@10": bm25_macro, "Delta vs Full": round(bm25_macro - full_macro, 5)},
    ]
    df_ablation = pd.DataFrame(ablation_rows)
    df_ablation.to_csv(table_dir / "ablation_study.csv", index=False)

    # Per-Query Detailed CSV
    df_per_query = pd.DataFrame(per_query_records)
    df_per_query.to_csv(table_dir / "per_query_comparison.csv", index=False)

    # ══════════════════════════════════════════════════════════════════════════
    # PUBLICATION FIGURES
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("Generating publication figures in outputs/a2/figures/...")

    # Figure 1: Model Comparison (Macro nDCG@10)
    plt.figure(figsize=(9, 5))
    plot_models = ["BM25", "TF-IDF", "Naive RRF (BM25+Dense)", "Dense (bge-small)", "LambdaMART (Hybrid)", "LambdaMART + Temporal Proximity"]
    plot_df = df_main[df_main["Model"].isin(plot_models)].copy()
    plot_df["Order"] = plot_df["Model"].apply(lambda x: plot_models.index(x))
    plot_df = plot_df.sort_values(by="Order")

    colors = ["#7f7f7f", "#bcbd22", "#e377c2", "#1f77b4", "#2ca02c", "#d62728"]
    bars = plt.bar(plot_df["Model"], plot_df["Macro nDCG@10"], color=colors, width=0.55, edgecolor="black", linewidth=0.8)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, h + 0.005, f"{h:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.title("RETECO Sub-track 1a: Macro nDCG@10 on Dev Across Benchmark Domains", fontsize=12, fontweight="bold")
    plt.ylabel("Macro nDCG@10 (Official Metric)", fontsize=11)
    plt.xticks(rotation=20, ha="right", fontsize=10)
    plt.ylim(0, max(plot_df["Macro nDCG@10"]) * 1.18)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "model_comparison_macro.png", dpi=300)
    plt.close()

    # Figure 2: Per-Domain nDCG@10
    plt.figure(figsize=(10, 5))
    x = np.arange(len(domains))
    width = 0.2
    bm25_vals = [df_main.loc[df_main["Model"] == "BM25", d].values[0] for d in domains]
    dense_vals = [df_main.loc[df_main["Model"] == "Dense (bge-small)", d].values[0] for d in domains]
    lgbm_vals = [df_main.loc[df_main["Model"] == "LambdaMART (Hybrid)", d].values[0] for d in domains]
    temp_vals = [df_main.loc[df_main["Model"] == "LambdaMART + Temporal Proximity", d].values[0] for d in domains]

    plt.bar(x - 1.5 * width, bm25_vals, width, label="BM25", color="#7f7f7f", edgecolor="black", linewidth=0.7)
    plt.bar(x - 0.5 * width, dense_vals, width, label="Dense (bge-small)", color="#1f77b4", edgecolor="black", linewidth=0.7)
    plt.bar(x + 0.5 * width, lgbm_vals, width, label="LambdaMART (Hybrid)", color="#2ca02c", edgecolor="black", linewidth=0.7)
    plt.bar(x + 1.5 * width, temp_vals, width, label="LambdaMART + Temporal", color="#d62728", edgecolor="black", linewidth=0.7)

    plt.title("Per-Domain Retrieval Performance (nDCG@10)", fontsize=12, fontweight="bold")
    plt.ylabel("nDCG@10", fontsize=11)
    plt.xticks(x, [d.capitalize() for d in domains], fontsize=11)
    plt.legend(frameon=True, fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "per_domain_ndcg10.png", dpi=300)
    plt.close()

    # Figure 3: Top Feature Importances (Macro Gain)
    plt.figure(figsize=(8, 6))
    top_feats = df_feat.head(12).sort_values(by="Macro Gain", ascending=True)
    plt.barh(top_feats["Feature"], top_feats["Macro Gain"] * 100, color="#17becf", edgecolor="black", linewidth=0.7)
    for i, v in enumerate(top_feats["Macro Gain"] * 100):
        plt.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
    plt.title("Top Feature Importances (Macro Split Gain %)", fontsize=12, fontweight="bold")
    plt.xlabel("Split Gain (%)", fontsize=11)
    plt.xlim(0, max(top_feats["Macro Gain"] * 100) * 1.15)
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "feature_importance.png", dpi=300)
    plt.close()

    logger.info(f"Pipeline completed successfully in {time.time()-t_start:.1f}s.")
    return {
        "main_results": df_main.to_dict(orient="records"),
        "ablation_results": df_ablation.to_dict(orient="records"),
        "oracle_recall": df_oracle.to_dict(orient="records"),
    }


if __name__ == "__main__":
    cfg_file = sys.argv[1] if len(sys.argv) > 1 else "configs/a2_default.yaml"
    run_pipeline(cfg_file)
