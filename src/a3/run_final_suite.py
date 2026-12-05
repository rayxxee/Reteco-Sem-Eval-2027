"""
src/a3/run_final_suite.py
Prompt 8: Final full multi-seed runs & unified evaluation across all comparison systems.

1. Builds unified 5-group feature matrix (dense, lexical, temporal, temporal_parse,
   cross_encoder) on Dense-512 pool -> data/processed/a3/features_proposed_a3_full_{train,dev}.parquet.
2. Runs 5-fold StratifiedGroupKFold CV on TRAIN queries ONLY (73 queries) to select
   the Proposed-A3 Full architecture (standard vs residual LambdaRank + regularization).
3. Trains & evaluates Proposed-A3 Full across 5 seeds (42..46), saving LightGBM
   checkpoints, run files, JSON logs, and dev predictions.
4. Re-evaluates ALL comparison systems (25 systems) with the exact same
   evaluate_run_a3 scorer, saves per-query scores to
   outputs/a3/predictions/per_query_scores_a3.parquet, and writes:
   - outputs/a3/tables/proposed_a3_full_cv.csv
   - outputs/a3/tables/main_results_a3.csv
   - outputs/a3/tables/compute_cost.csv
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_qrels
from src.a2.eval_utils import read_trec_run, validate_run_file, write_trec_run
from src.a2.rerank_a2 import downsample_negatives_per_query, evaluate_predictions_to_run
from src.a3.experiment_logger import (
    A3_METRICS,
    evaluate_run_a3,
    get_peak_ram_mb,
    log_experiment_run,
    save_predictions,
)
from src.a3.first_stage_fusion import (
    build_train_qrels,
    load_yaml,
    prepare_lgbm_sorted,
    score_subset_macro_ndcg,
)

DOMAINS = ["quant", "law", "workplace"]


def build_or_load_full_features(proc_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Merge Dense-512 + CE features with Temporal Parse features and cache."""
    tr_out = proc_dir / "features_proposed_a3_full_train.parquet"
    dv_out = proc_dir / "features_proposed_a3_full_dev.parquet"
    if tr_out.exists() and dv_out.exists():
        return pd.read_parquet(tr_out), pd.read_parquet(dv_out)

    ce_tr = pd.read_parquet(proc_dir / "features_dense512_ce_train.parquet")
    ce_dv = pd.read_parquet(proc_dir / "features_dense512_ce_dev.parquet")
    tp_tr = pd.read_parquet(proc_dir / "temporal_parse_features_train.parquet")
    tp_dv = pd.read_parquet(proc_dir / "temporal_parse_features_dev.parquet")

    full_tr = ce_tr.merge(tp_tr, on=["domain", "query_id", "doc_id"], how="left")
    full_dv = ce_dv.merge(tp_dv, on=["domain", "query_id", "doc_id"], how="left")
    assert len(full_tr) == len(ce_tr) and len(full_dv) == len(ce_dv)
    for col in ["tp_has_constraint", "tp_has_year_bound", "tp_satisfies_bound", "tp_violation_dist", "tp_soft_boost"]:
        full_tr[col] = full_tr[col].fillna(0.0).astype(np.float32)
        full_dv[col] = full_dv[col].fillna(0.0).astype(np.float32)

    full_tr.to_parquet(tr_out, index=False)
    full_dv.to_parquet(dv_out, index=False)
    return full_tr, full_dv


def run_cv_selection(
    train_df: pd.DataFrame,
    features: List[str],
    cfg: dict,
    train_qrels: Dict[str, Dict[str, set]],
) -> Tuple[dict, pd.DataFrame]:
    """5-fold StratifiedGroupKFold Train-CV to select Proposed-A3 Full architecture."""
    cv_cfg = cfg["cv"]
    n_splits = int(cv_cfg["n_splits"])
    seed_cv = int(cv_cfg["random_state"])
    max_neg = int(cv_cfg["max_negatives_per_query"])
    es_rounds = int(cv_cfg["early_stopping_rounds"])
    max_est = int(cv_cfg["max_estimators"])

    unique_q = train_df[["domain", "query_id"]].drop_duplicates().sort_values(["domain", "query_id"]).reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed_cv)
    folds = list(sgkf.split(unique_q, unique_q["domain"], groups=unique_q["query_id"]))

    fold_data = []
    for f_idx, (tr_idx, va_idx) in enumerate(folds):
        tr_qids = set(unique_q.iloc[tr_idx]["query_id"])
        va_qids = set(unique_q.iloc[va_idx]["query_id"])
        f_tr = downsample_negatives_per_query(train_df[train_df["query_id"].isin(tr_qids)].copy(), max_negatives=max_neg, seed=seed_cv + f_idx)
        X_tr, y_tr, g_tr, df_tr_s = prepare_lgbm_sorted(f_tr, features)
        f_va = train_df[train_df["query_id"].isin(va_qids)].copy()
        X_va, y_va, g_va, df_va_s = prepare_lgbm_sorted(f_va, features)
        fold_data.append((X_tr, y_tr, g_tr, df_tr_s, X_va, y_va, g_va, df_va_s))

    rows = []
    best_overall = None

    for family_name, fcfg in cfg["candidates"].items():
        grid = list(itertools.product(
            fcfg["init_scales"],
            fcfg["num_leaves"],
            fcfg["min_child_samples"],
            fcfg["reg_lambda"],
        ))
        for init_scale, nl, mcs, rl in grid:
            f_scores = []
            best_iters = []
            for X_tr, y_tr, g_tr, df_tr_s, X_va, y_va, g_va, df_va_s in fold_data:
                init_tr = float(init_scale) * df_tr_s["dense_score_z"].values.astype(np.float64) if init_scale > 0 else None
                init_va = float(init_scale) * df_va_s["dense_score_z"].values.astype(np.float64) if init_scale > 0 else None

                ranker = lgb.LGBMRanker(
                    objective="lambdarank",
                    n_estimators=max_est,
                    num_leaves=int(nl),
                    min_child_samples=int(mcs),
                    learning_rate=float(fcfg["learning_rate"]),
                    reg_lambda=float(rl),
                    subsample=float(fcfg["subsample"]),
                    subsample_freq=1,
                    colsample_bytree=float(fcfg["colsample_bytree"]),
                    random_state=seed_cv,
                    n_jobs=4,
                    verbose=-1,
                )
                fit_kw: Dict[str, Any] = dict(
                    group=g_tr,
                    eval_set=[(X_va, y_va)],
                    eval_group=[g_va],
                    eval_at=[10],
                    callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
                )
                if init_tr is not None:
                    fit_kw["init_score"] = init_tr
                    fit_kw["eval_init_score"] = [init_va]
                ranker.fit(X_tr, y_tr, **fit_kw)
                best_iters.append(max(5, int(ranker.best_iteration_ or 10)))

                raw_pred = ranker.predict(X_va)
                pred_va = (init_va + raw_pred) if init_va is not None else raw_pred
                f_scores.append(score_subset_macro_ndcg(df_va_s, pred_va, train_qrels))

            m_cv = float(np.mean(f_scores))
            s_cv = float(np.std(f_scores))
            res_n_est = max(5, int(round(np.mean(best_iters))))
            cand = {
                "family": family_name,
                "init_scale": float(init_scale),
                "num_leaves": int(nl),
                "min_child_samples": int(mcs),
                "reg_lambda": float(rl),
                "learning_rate": float(fcfg["learning_rate"]),
                "subsample": float(fcfg["subsample"]),
                "colsample_bytree": float(fcfg["colsample_bytree"]),
                "resolved_n_estimators": res_n_est,
                "cv_ndcg10_mean": round(m_cv, 5),
                "cv_ndcg10_std": round(s_cv, 5),
            }
            rows.append(cand)
            if (
                best_overall is None
                or m_cv > best_overall["cv_ndcg10_mean"] + 1e-6
                or (abs(m_cv - best_overall["cv_ndcg10_mean"]) <= 1e-6 and s_cv < best_overall["cv_ndcg10_std"])
            ):
                best_overall = cand

    df_cv = pd.DataFrame(rows).sort_values(["cv_ndcg10_mean", "cv_ndcg10_std"], ascending=[False, True]).reset_index(drop=True)
    return best_overall, df_cv


def train_and_save_proposed_a3(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    features: List[str],
    best_cfg: dict,
    cfg_path: Path,
    seeds: List[int],
    max_neg: int,
    dev_qrels: Dict[str, dict],
    valid_docs: set,
    expected_dev_qids: set,
    run_dir: Path,
    ckpt_dir: Path,
) -> Tuple[List[float], List[float], int]:
    """Train Proposed-A3 Full for 5 seeds, saving checkpoints, runs, logs, and dev predictions."""
    dev_sorted = dev_df.sort_values(by=["domain", "query_id", "doc_id"]).reset_index(drop=True)
    X_dev = dev_sorted[features].values.astype(np.float32)
    init_scale = float(best_cfg["init_scale"])
    init_dev = init_scale * dev_sorted["dense_score_z"].values.astype(np.float64) if init_scale > 0 else None

    train_times, infer_times, tree_counts = [], [], []
    all_seed_preds = []

    for seed in seeds:
        t0 = time.perf_counter()
        tr_down = downsample_negatives_per_query(train_df, max_negatives=max_neg, seed=seed)
        X_tr, y_tr, g_tr, df_tr_s = prepare_lgbm_sorted(tr_down, features)
        init_tr = init_scale * df_tr_s["dense_score_z"].values.astype(np.float64) if init_scale > 0 else None

        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=int(best_cfg["resolved_n_estimators"]),
            num_leaves=int(best_cfg["num_leaves"]),
            min_child_samples=int(best_cfg["min_child_samples"]),
            learning_rate=float(best_cfg["learning_rate"]),
            reg_lambda=float(best_cfg["reg_lambda"]),
            subsample=float(best_cfg["subsample"]),
            subsample_freq=1,
            colsample_bytree=float(best_cfg["colsample_bytree"]),
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        if init_tr is not None:
            ranker.fit(X_tr, y_tr, group=g_tr, init_score=init_tr)
        else:
            ranker.fit(X_tr, y_tr, group=g_tr)
        t_train = time.perf_counter() - t0
        train_times.append(t_train)

        t1 = time.perf_counter()
        raw_dev = ranker.predict(X_dev)
        preds = (init_dev + raw_dev) if init_dev is not None else raw_dev
        t_infer = time.perf_counter() - t1
        infer_times.append(t_infer)
        all_seed_preds.append(preds)

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"final_proposed_a3_seed{seed}.txt"
        ranker.booster_.save_model(str(ckpt_path))
        tree_counts.append(int(ranker.booster_.num_trees()))

        flat_run = evaluate_predictions_to_run(dev_sorted, preds, top_k=100)
        rf = run_dir / f"final_proposed_a3_seed{seed}.run"
        write_trec_run(rf, flat_run, run_id=f"final_proposed_a3_seed{seed}", top_k=100)
        val = validate_run_file(rf, expected_qids=expected_dev_qids, valid_doc_ids=valid_docs)
        assert val["is_valid"], f"Invalid final_proposed_a3 run {rf}: {val['errors']}"

        _, agg = evaluate_run_a3(flat_run, dev_qrels)
        log_experiment_run(
            log_id=f"final_proposed_a3_seed{seed}",
            system_name="Proposed-A3 Full (5-group LambdaRank)",
            config_path=cfg_path,
            seed=seed,
            train_wall_seconds=t_train,
            infer_wall_seconds=t_infer,
            metrics=agg,
            run_files=[rf],
            extra={"cv_selected": best_cfg, "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/")},
        )

    pred_df = dev_sorted[["domain", "query_id", "doc_id", "label"]].copy()
    for seed, p in zip(seeds, all_seed_preds):
        pred_df[f"pred_seed{seed}"] = p
    pred_df["pred_mean"] = np.mean(all_seed_preds, axis=0)
    save_predictions(pred_df, "proposed_a3_full_dev_preds.parquet")

    meta_out = ckpt_dir / "final_proposed_a3_meta.json"
    meta_out.write_text(json.dumps({"features": features, "best_cv_config": best_cfg}, indent=2), encoding="utf-8")

    # Estimate LGBM scalar parameter count (leaf values + internal split thresholds & feature indices ~ 3*num_leaves per tree)
    avg_trees = float(np.mean(tree_counts))
    param_est = int(round(avg_trees * best_cfg["num_leaves"] * 3))
    return train_times, infer_times, param_est


def load_run_for_spec(pattern: str, seed: Any) -> Dict[str, Dict[str, List[Tuple[str, float]]]]:
    """Load either per-domain split runs or a single combined dev run."""
    if "{domain}" in pattern:
        out = {}
        for dom in DOMAINS:
            p = ROOT / pattern.format(domain=dom, seed=seed)
            out[dom] = read_trec_run(p)
        return out
    p = ROOT / pattern.format(seed=seed)
    return read_trec_run(p)


def log_stats_for_prefix(prefix: str, seeds: List[int]) -> Tuple[float, float, float]:
    """Read mean train_s, infer_s, and max peak_ram_mb from logs matching prefix."""
    log_dir = ROOT / "outputs" / "a3" / "logs"
    tr_vals, inf_vals, ram_vals = [], [], []
    if not seeds:
        p = log_dir / f"{prefix}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            return float(d.get("train_wall_seconds", 0.0)), float(d.get("infer_wall_seconds", 0.0)), float(d.get("peak_ram_mb", 0.0))
        return 0.0, 0.0, 0.0
    for s in seeds:
        p = log_dir / f"{prefix}_seed{s}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            tr_vals.append(float(d.get("train_wall_seconds", 0.0)))
            inf_vals.append(float(d.get("infer_wall_seconds", 0.0)))
            ram_vals.append(float(d.get("peak_ram_mb", 0.0)))
    return (
        float(np.mean(tr_vals)) if tr_vals else 0.0,
        float(np.mean(inf_vals)) if inf_vals else 0.0,
        float(np.max(ram_vals)) if ram_vals else 0.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/a3/final_proposed_a3.yaml")
    args = parser.parse_args()

    base_cfg = load_yaml(ROOT / "configs" / "a3" / "base.yaml")
    final_cfg = load_yaml(ROOT / args.config)
    data_root = ROOT / base_cfg["paths"]["data_root"]
    proc_dir = ROOT / base_cfg["paths"]["processed_dir"]
    run_dir = ROOT / base_cfg["paths"]["run_dir"]
    ckpt_dir = ROOT / base_cfg["paths"]["checkpoint_dir"]
    table_dir = ROOT / base_cfg["paths"]["table_dir"]
    pred_dir = ROOT / base_cfg["paths"]["prediction_dir"]

    dev_qrels = {d: load_qrels(data_root / d, "dev") for d in DOMAINS}
    valid_docs = set().union(*(set(load_corpus(data_root / d)[0]) for d in DOMAINS))
    expected_dev_qids = set().union(*(set(dev_qrels[d].keys()) for d in DOMAINS))

    full_tr, full_dv = build_or_load_full_features(proc_dir)
    train_qrels = build_train_qrels(full_tr)
    all_features = [f for grp in final_cfg["feature_groups"].values() for f in grp]

    print(f"Running 5-fold Train-CV selection over {len(all_features)} features (5 groups)...")
    best_cfg, df_cv = run_cv_selection(full_tr, all_features, final_cfg, train_qrels)
    df_cv.to_csv(table_dir / "proposed_a3_full_cv.csv", index=False)
    print("Top 5 CV configs (Train only):")
    print(df_cv.head(5).to_string(index=False))
    print(f"\nCV-selected Proposed-A3 Full: {best_cfg}")

    t_tr_list, t_inf_list, lgb_params = train_and_save_proposed_a3(
        train_df=full_tr,
        dev_df=full_dv,
        features=all_features,
        best_cfg=best_cfg,
        cfg_path=ROOT / args.config,
        seeds=list(final_cfg["seeds"]),
        max_neg=int(final_cfg["cv"]["max_negatives_per_query"]),
        dev_qrels=dev_qrels,
        valid_docs=valid_docs,
        expected_dev_qids=expected_dev_qids,
        run_dir=run_dir,
        ckpt_dir=ckpt_dir,
    )

    # Full unified evaluation matrix across all 25 A2+A3 comparison systems
    # (system_name, category, seeds, run_pattern, cost_meta)
    systems_spec = [
        ("Random Baseline", "Trivial / Lexical", [42, 43, 44, 45, 46], "outputs/a2/runs/random_{domain}_dev_s{seed}.run",
         {"params": "0", "train_s": 0.0, "infer_s": 0.01, "ram_mb": 120.0, "hw": "CPU (8 cores)", "gpu": "No"}),
        ("BM25-Raw (StarterKit, A2)", "Lexical Baseline", [], "outputs/a2/runs/bm25_{domain}_dev.run",
         {"params": "2 (k1, b)", "train_s": 0.0, "infer_s": 12.5, "ram_mb": 420.0, "hw": "CPU (8 cores)", "gpu": "No"}),
        ("BM25-Clean (noHTML+SW)", "Lexical Baseline", [], "outputs/a3/runs/bm25_clean_{domain}_dev.run",
         {"params": "2 (k1, b)", "train_s": 0.0, "infer_s": 18.2, "ram_mb": 650.0, "hw": "CPU (8 cores)", "gpu": "No"}),
        ("TF-IDF", "Lexical Baseline", [], "outputs/a2/runs/tfidf_{domain}_dev.run",
         {"params": "vocab TF-IDF", "train_s": 0.0, "infer_s": 14.1, "ram_mb": 580.0, "hw": "CPU (8 cores)", "gpu": "No"}),
        ("Classical LGBM (BM25-Raw@50)", "Classical ML", [42, 43, 44, 45, 46], "outputs/a2/runs/classical_seed{seed}.run",
         {"params": "~1,200 (GBDT)", "train_s": 0.15, "infer_s": 0.01, "ram_mb": 314.1, "hw": "CPU (8 cores)", "gpu": "No"}),
        ("Classical LGBM (BM25-Clean@50)", "Classical ML", [42, 43, 44, 45, 46], "outputs/a3/runs/classical_bm25clean_seed{seed}.run",
         {"params": "~1,200 (GBDT)", "log_prefix": "classical_bm25clean", "hw": "CPU (8 cores)", "gpu": "No"}),
        ("Frozen Dense-256 (bge-small)", "Dense Bi-Encoder", [], "outputs/a2/runs/dense_{domain}_dev.run",
         {"params": "33.4M", "train_s": 0.0, "infer_s": 420.0, "ram_mb": 1450.0, "hw": "Colab T4 (cached)", "gpu": "Yes (encode)"}),
        ("Frozen Dense-512 (bge-small)", "Dense Bi-Encoder", [], "outputs/a3/runs/dense512_{domain}_dev.run",
         {"params": "33.4M", "train_s": 0.0, "infer_s": 780.0, "ram_mb": 1620.0, "hw": "Colab T4 (cached)", "gpu": "Yes (encode)"}),
        ("RRF (BM25-Raw + Dense-256, A2)", "Hybrid Fusion", [], "outputs/a2/runs/rrf_{domain}_dev.run",
         {"params": "1 (k=60)", "train_s": 0.0, "infer_s": 0.05, "ram_mb": 314.1, "hw": "CPU (8 cores)", "gpu": "No"}),
        ("RRF-Clean512 (BM25-Clean + Dense-512)", "Hybrid Fusion", [], "outputs/a3/runs/rrf_clean512_{domain}_dev.run",
         {"params": "1 (k=60)", "log_prefix": "rrf_clean512_deterministic", "hw": "CPU (8 cores)", "gpu": "No"}),
        ("A2 Proposed-256 (LambdaRank)", "A2 Reranker", [42, 43, 44, 45, 46], "outputs/a2/runs/proposed_seed{seed}.run",
         {"params": "~9,300 (GBDT)", "train_s": 0.25, "infer_s": 0.02, "ram_mb": 520.0, "hw": "CPU (8 cores)", "gpu": "No"}),
        ("A2 Proposed-512 (LambdaRank)", "A2 Reranker", [42, 43, 44, 45, 46], "outputs/a2/runs/a6b_seed{seed}.run",
         {"params": "~9,300 (GBDT)", "train_s": 0.26, "infer_s": 0.02, "ram_mb": 540.0, "hw": "CPU (8 cores)", "gpu": "No"}),
        ("Proposed-A3 Stage-1 (Interp alpha=0.3)", "A3 Reranker", [42, 43, 44, 45, 46], "outputs/a3/runs/3b_dense512_interp_a_seed{seed}.run",
         {"params": "~4,500 (GBDT)", "log_prefix": "3b_dense512_interp_a", "hw": "CPU (8 cores)", "gpu": "No"}),
        ("Proposed-A3 Residual (Dense-512)", "A3 Reranker", [42, 43, 44, 45, 46], "outputs/a3/runs/3c_dense512_residual_seed{seed}.run",
         {"params": "~1,680 (GBDT)", "log_prefix": "3c_dense512_residual", "hw": "CPU (8 cores)", "gpu": "No"}),
        ("Proposed-A3 Residual + TempParse", "A3 Reranker", [42, 43, 44, 45, 46], "outputs/a3/runs/temp_residual_dense512_tp_feats_seed{seed}.run",
         {"params": "~1,680 (GBDT)", "log_prefix": "temp_residual_dense512_tp_feats", "hw": "CPU (8 cores)", "gpu": "No"}),
        ("Proposed-A3 Full (5-group LambdaRank)", "A3 Proposed", [42, 43, 44, 45, 46], "outputs/a3/runs/final_proposed_a3_seed{seed}.run",
         {"params": f"{lgb_params:,} (GBDT + MiniLM feat)", "train_s": float(np.mean(t_tr_list)), "infer_s": 182.75 + float(np.mean(t_inf_list)),
          "ram_mb": get_peak_ram_mb(), "hw": "CPU (8 cores)", "gpu": "No"}),
        ("Dense-512 + Hard Temporal Filter (tol=0)", "Temporal Heuristic", [], "outputs/a3/runs/temp_dense512_hard_demote_tol0_dev.run",
         {"params": "rules + spaCy", "infer_s": 0.42, "log_prefix": "temp_dense512_hard_demote_tol0_dev", "hw": "CPU (8 cores)", "gpu": "No"}),
        ("CE (MiniLM-L-6-v2) top-20", "Cross-Encoder", [], "outputs/a3/runs/ce_minilm_k20_dev.run",
         {"params": "22.7M", "log_prefix": "ce_minilm_k20_dev", "hw": "CPU (8 cores)", "gpu": "No"}),
        ("CE (MiniLM-L-6-v2) top-30", "Cross-Encoder", [], "outputs/a3/runs/ce_minilm_k30_dev.run",
         {"params": "22.7M", "log_prefix": "ce_minilm_k30_dev", "hw": "CPU (8 cores)", "gpu": "No"}),
        ("CE (MiniLM-L-6-v2) top-50", "Cross-Encoder", [], "outputs/a3/runs/ce_minilm_k50_dev.run",
         {"params": "22.7M", "log_prefix": "ce_minilm_k50_dev", "hw": "CPU (8 cores)", "gpu": "No"}),
        ("CE (bge-reranker-base) top-20", "Cross-Encoder", [], "outputs/a3/runs/ce_bge_reranker_k20_dev.run",
         {"params": "278M", "log_prefix": "ce_bge_reranker_k20_dev", "hw": "Colab T4 GPU", "gpu": "Yes (rerank)"}),
        ("CE (bge-reranker-base) top-30", "Cross-Encoder", [], "outputs/a3/runs/ce_bge_reranker_k30_dev.run",
         {"params": "278M", "log_prefix": "ce_bge_reranker_k30_dev", "hw": "Colab T4 GPU", "gpu": "Yes (rerank)"}),
        ("CE (bge-reranker-base) top-50", "Cross-Encoder", [], "outputs/a3/runs/ce_bge_reranker_k50_dev.run",
         {"params": "278M", "log_prefix": "ce_bge_reranker_k50_dev", "hw": "Colab T4 GPU", "gpu": "Yes (rerank)"}),
        ("LambdaRank + MiniLM CE", "A3 CE-Fusion", [42, 43, 44, 45, 46], "outputs/a3/runs/ce_minilm_lambdarank_seed{seed}.run",
         {"params": "~3,600 (GBDT + MiniLM)", "log_prefix": "ce_minilm_lambdarank", "infer_s": 182.75, "hw": "CPU (8 cores)", "gpu": "No"}),
        ("LambdaRank + Both CE", "A3 CE-Fusion", [42, 43, 44, 45, 46], "outputs/a3/runs/ce_both_lambdarank_seed{seed}.run",
         {"params": "~3,600 (GBDT + Both CE)", "log_prefix": "ce_both_lambdarank", "infer_s": 192.78, "hw": "CPU + Colab T4", "gpu": "Yes (bge CE)"}),
        ("Fine-Tuned BGE (Random Neg Control)", "Contrastive FT", [42, 43, 44], "outputs/a3/runs/ft_bge_random_neg_seed{seed}_{domain}_dev.run",
         {"params": "33.4M (FT)", "train_s": 75.0, "infer_s": 7.5, "ram_mb": 469.5, "hw": "Colab A100 GPU", "gpu": "Yes (FT+enc)"}),
        ("Fine-Tuned BGE (Temporal Hard Negs)", "Contrastive FT", [42, 43, 44], "outputs/a3/runs/ft_bge_hard_neg_seed{seed}_{domain}_dev.run",
         {"params": "33.4M (FT)", "train_s": 75.0, "infer_s": 7.5, "ram_mb": 469.4, "hw": "Colab A100 GPU", "gpu": "Yes (FT+enc)"}),
    ]

    main_rows = []
    cost_rows = []
    pq_records = []

    for sys_name, cat, seeds, pat, cmeta in systems_spec:
        run_seeds = seeds if seeds else ["det"]
        seed_aggs = []
        for s in run_seeds:
            run_obj = load_run_for_spec(pat, s)
            pq, agg = evaluate_run_a3(run_obj, dev_qrels)
            seed_aggs.append(agg)
            for dom in DOMAINS:
                for qid, mdict in pq[dom].items():
                    pq_records.append({
                        "system": sys_name,
                        "category": cat,
                        "seed": str(s),
                        "domain": dom,
                        "qid": str(qid),
                        **{m: float(mdict[m]) for m in A3_METRICS},
                    })

        q_mean = float(np.mean([a["per_domain"]["quant"]["ndcg_cut_10"] for a in seed_aggs]))
        l_mean = float(np.mean([a["per_domain"]["law"]["ndcg_cut_10"] for a in seed_aggs]))
        w_mean = float(np.mean([a["per_domain"]["workplace"]["ndcg_cut_10"] for a in seed_aggs]))
        mac_vals = [a["macro"]["ndcg_cut_10"] for a in seed_aggs]
        mac_mean, mac_std = float(np.mean(mac_vals)), float(np.std(mac_vals))
        r10 = float(np.mean([a["macro"]["recall_10"] for a in seed_aggs]))
        r100 = float(np.mean([a["macro"]["recall_100"] for a in seed_aggs]))
        m10 = float(np.mean([a["macro"]["map_cut_10"] for a in seed_aggs]))
        mrr = float(np.mean([a["macro"]["recip_rank"] for a in seed_aggs]))

        stoch = "deterministic" if not seeds else f"{len(seeds)} seeds ({seeds[0]}-{seeds[-1]})"
        fmt = f"{mac_mean:.4f} (det.)" if not seeds else f"{mac_mean:.4f} ± {mac_std:.4f}"

        main_rows.append({
            "system": sys_name,
            "category": cat,
            "stochasticity": stoch,
            "quant_ndcg10": f"{q_mean:.4f}",
            "law_ndcg10": f"{l_mean:.4f}",
            "workplace_ndcg10": f"{w_mean:.4f}",
            "macro_ndcg10_mean": f"{mac_mean:.4f}",
            "macro_ndcg10_std": f"{mac_std:.4f}",
            "macro_ndcg10_fmt": fmt,
            "recall_10": f"{r10:.4f}",
            "recall_100": f"{r100:.4f}",
            "map_10": f"{m10:.4f}",
            "mrr": f"{mrr:.4f}",
        })

        tr_s = float(cmeta.get("train_s", 0.0))
        inf_s = float(cmeta.get("infer_s", 0.0))
        ram_mb = float(cmeta.get("ram_mb", 0.0))
        if "log_prefix" in cmeta:
            l_tr, l_inf, l_ram = log_stats_for_prefix(cmeta["log_prefix"], seeds)
            if "train_s" not in cmeta:
                tr_s = l_tr
            if "infer_s" not in cmeta:
                inf_s = l_inf
            if "ram_mb" not in cmeta and l_ram > 0:
                ram_mb = l_ram

        cost_rows.append({
            "system": sys_name,
            "category": cat,
            "param_count": cmeta["params"],
            "train_time_s": f"{tr_s:.2f}",
            "infer_ms_per_query": f"{(inf_s * 1000.0 / 32.0):.2f}",
            "peak_ram_mb": f"{ram_mb:.1f}",
            "hardware": cmeta["hw"],
            "gpu_required": cmeta["gpu"],
        })

    df_main = pd.DataFrame(main_rows)
    df_cost = pd.DataFrame(cost_rows)
    df_pq = pd.DataFrame(pq_records)

    df_main.to_csv(table_dir / "main_results_a3.csv", index=False)
    df_cost.to_csv(table_dir / "compute_cost.csv", index=False)
    df_pq.to_parquet(pred_dir / "per_query_scores_a3.parquet", index=False)

    print(f"\nSaved {table_dir / 'main_results_a3.csv'} ({len(df_main)} systems):")
    print(df_main[["system", "quant_ndcg10", "law_ndcg10", "workplace_ndcg10", "macro_ndcg10_fmt", "recall_10", "mrr"]].to_string(index=False))


if __name__ == "__main__":
    main()
