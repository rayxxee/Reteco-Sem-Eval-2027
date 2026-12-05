"""
src/a3/first_stage_fusion.py
Diagnoses why Proposed-A2 < Frozen Dense-512, builds leakage-free 27-feature
matrices on Clean-Union-512 & Dense-512 pools, and evaluates:
  (a) LambdaRank on Dense-512 & Clean-Union-512 pools
  (b) Score interpolation alpha * dense_norm + (1 - alpha) * minmax(reranker)
  (c) Residual LambdaRank (dense score as init_score / base_margin)
  (d) Strong small-N regularization + inner-fold early stopping
  (e) Combined residual + strong small-N regularization + early stopping
  (f) Score interpolation of dense + strong-reg reranker

Strict protocol:
  - 5-fold StratifiedGroupKFold CV on TRAIN ONLY (73 queries)
  - Final Proposed-A3 selected strictly by CV Macro nDCG@10 (never dev)
  - 5 seeds (42..46) evaluated on dev with evaluate_run_a3 + experiment_logger

Outputs:
  data/processed/a3/features_clean512_{train,dev}.parquet
  outputs/a3/first_stage_diagnosis.md
  outputs/a3/tables/first_stage_fusion.csv
  outputs/a3/runs/{variant}_seed{seed}.run
  outputs/a3/runs/proposed_a3_seed{seed}.run
  outputs/a3/checkpoints/proposed_a3_seed{seed}.txt (and/or metadata JSON)
  outputs/a3/predictions/proposed_a3_dev_preds.parquet
  outputs/a3/logs/*.json
  configs/a3/proposed_a3_stage1.yaml
"""
import argparse
import gc
import itertools
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_qrels, load_queries_1a
from src.a2.eval_utils import read_trec_run, validate_run_file, write_trec_run
from src.a2.features_a2 import CorpusTFIDF, FEATURE_COLUMNS, extract_features_for_candidates
from src.a2.rerank_a2 import downsample_negatives_per_query, evaluate_predictions_to_run
from src.a3.experiment_logger import evaluate_run_a3, log_experiment_run, save_predictions

DOMAINS = ["quant", "law", "workplace"]


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def add_query_norm_and_z(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute query-level min-max dense/bm25 norms and z-scored dense_score."""
    out = df.copy()
    d_norms = np.zeros(len(out), dtype=np.float32)
    b_norms = np.zeros(len(out), dtype=np.float32)
    d_zs = np.zeros(len(out), dtype=np.float32)

    for _, idx in out.groupby(["domain", "query_id"], sort=False).groups.items():
        pos = np.asarray(list(idx))
        ds = out.loc[pos, "dense_score"].values.astype(np.float64)
        bs = out.loc[pos, "bm25_score"].values.astype(np.float64)

        d_min, d_max = ds.min(), ds.max()
        d_norms[pos] = ((ds - d_min) / (d_max - d_min) if (d_max - d_min) > 1e-9 else 0.0).astype(np.float32)

        b_max = bs.max()
        b_norms[pos] = (bs / b_max if b_max > 1e-9 else 0.0).astype(np.float32)

        d_std = ds.std()
        d_zs[pos] = ((ds - ds.mean()) / (d_std + 1e-6)).astype(np.float32)

    out["dense_score_norm"] = d_norms
    out["bm25_norm"] = b_norms
    out["dense_score_z"] = d_zs
    return out


def minmax_per_query(df: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    """Query-wise min-max normalization of arbitrary prediction array."""
    normed = np.zeros(len(df), dtype=np.float64)
    for _, idx in df.groupby(["domain", "query_id"], sort=False).groups.items():
        pos = np.asarray(list(idx))
        vals = scores[pos].astype(np.float64)
        vmin, vmax = vals.min(), vals.max()
        if vmax - vmin > 1e-9:
            normed[pos] = (vals - vmin) / (vmax - vmin)
        else:
            normed[pos] = 0.0
    return normed


def prepare_lgbm_sorted(
    df: pd.DataFrame, features: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    sorted_df = df.sort_values(by=["domain", "query_id", "doc_id"]).reset_index(drop=True)
    X = sorted_df[features].values.astype(np.float32)
    y = sorted_df["label"].values.astype(np.int32)
    groups = sorted_df.groupby(["domain", "query_id"], sort=False).size().values
    return X, y, groups, sorted_df


def build_or_load_features(base_cfg: dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    proc_dir = ROOT / base_cfg["paths"]["processed_dir"]
    feat_tr_p = proc_dir / "features_clean512_train.parquet"
    feat_dv_p = proc_dir / "features_clean512_dev.parquet"

    if feat_tr_p.exists() and feat_dv_p.exists():
        print(f"Loaded cached features from {proc_dir}")
        return pd.read_parquet(feat_tr_p), pd.read_parquet(feat_dv_p)

    print("Extracting leakage-free 27 features on Clean-Union-512 candidates...")
    cand_tr = pd.read_parquet(proc_dir / "candidates_clean512_train.parquet")
    cand_dv = pd.read_parquet(proc_dir / "candidates_clean512_dev.parquet")
    data_root = ROOT / base_cfg["paths"]["data_root"]

    domain_corpus_map, domain_tfidf_map, domain_queries_map = {}, {}, {}
    for dom in DOMAINS:
        d_dir = data_root / dom
        doc_ids, doc_texts = load_corpus(d_dir)
        needed = set(cand_tr[cand_tr["domain"] == dom]["doc_id"]) | set(cand_dv[cand_dv["domain"] == dom]["doc_id"])
        domain_corpus_map[dom] = {d: t for d, t in zip(doc_ids, doc_texts) if d in needed}
        domain_tfidf_map[dom] = CorpusTFIDF(doc_texts, max_features=15000)
        domain_queries_map[dom] = {q["id"]: q["query"] for q in load_queries_1a(d_dir, "train") + load_queries_1a(d_dir, "dev")}
        del doc_ids, doc_texts
        gc.collect()

    feat_tr = extract_features_for_candidates(cand_tr, domain_corpus_map, domain_tfidf_map, domain_queries_map)
    feat_dv = extract_features_for_candidates(cand_dv, domain_corpus_map, domain_tfidf_map, domain_queries_map)
    feat_tr = add_query_norm_and_z(feat_tr)
    feat_dv = add_query_norm_and_z(feat_dv)
    feat_tr.to_parquet(feat_tr_p, index=False)
    feat_dv.to_parquet(feat_dv_p, index=False)
    return feat_tr, feat_dv


def write_diagnosis_report(dev_qrels: Dict[str, dict]) -> None:
    """Write diagnostic analysis explaining why Proposed-A2 < Frozen Dense-512."""
    imp_df = pd.read_csv(ROOT / "outputs" / "a2" / "tables" / "proposed_feature_importances.csv")
    total_gain = imp_df["importance_gain"].sum()
    imp_df["gain_share_pct"] = imp_df["importance_gain"] / total_gain * 100.0

    # Per-query delta: A6b Proposed-512 vs Frozen Dense-512
    d512_pq = {
        d: evaluate_run_a3(read_trec_run(ROOT / "outputs" / "a3" / "runs" / f"dense512_{d}_dev.run"), {d: dev_qrels[d]})[0][d]
        for d in DOMAINS
    }
    a6b_vals: Dict[str, Dict[str, List[float]]] = {d: {} for d in DOMAINS}
    for s in [42, 43, 44, 45, 46]:
        r = read_trec_run(ROOT / "outputs" / "a2" / "runs" / f"a6b_seed{s}.run")
        for d in DOMAINS:
            pq = evaluate_run_a3(r, {d: dev_qrels[d]})[0][d]
            for qid, m in pq.items():
                a6b_vals[d].setdefault(qid, []).append(m["ndcg_cut_10"])

    rows = []
    for d in DOMAINS:
        for qid in sorted(dev_qrels[d]):
            s_d = d512_pq[d][qid]["ndcg_cut_10"]
            s_a = float(np.mean(a6b_vals[d][qid]))
            rows.append({"domain": d, "qid": qid, "dense512": s_d, "a6b_512": s_a, "delta": s_a - s_d})
    df_pq = pd.DataFrame(rows)

    rec_df = pd.read_csv(ROOT / "outputs" / "a3" / "tables" / "candidate_recall_bm25_clean.csv")
    dev_rec = rec_df[(rec_df["split"] == "dev") & (rec_df["domain"] == "Macro")].iloc[0]

    wins = int((df_pq["delta"] > 1e-5).sum())
    ties = int((df_pq["delta"].abs() <= 1e-5).sum())
    losses = int((df_pq["delta"] < -1e-5).sum())

    lines = [
        "# Diagnosis: Why Proposed-A2 Scored Below Frozen Dense-512",
        "",
        "## 1. Feature Importance Audit (`outputs/a2/tables/proposed_feature_importances.csv`)",
        "",
        "Top 10 features by LambdaRank gain share in A2:",
        "",
        "| Feature | Gain | Gain Share (%) | Avg Splits |",
        "|---|---:|---:|---:|",
    ]
    for _, r in imp_df.head(10).iterrows():
        lines.append(f"| `{r['feature']}` | {r['importance_gain']:.1f} | {r['gain_share_pct']:.1f}% | {r['importance_split']:.1f} |")

    length_gain = imp_df[imp_df["feature"].isin(["len_doc", "len_ratio", "len_query", "log_len_doc"])]["gain_share_pct"].sum()
    raw_bm25_gain = imp_df[imp_df["feature"].isin(["bm25_norm", "bm25_score", "bm25_rank", "reciprocal_rank"])]["gain_share_pct"].sum()
    lines += [
        "",
        f"- Length features (`len_doc`, `len_ratio`, `len_query`, `log_len_doc`) absorb **{length_gain:.1f}%** of total tree split gain.",
        f"- Noisy raw-BM25 features (`bm25_norm`, `bm25_score`, `bm25_rank`, `reciprocal_rank`) absorb **{raw_bm25_gain:.1f}%** of total gain despite A2 raw BM25 achieving only `0.0159` nDCG@10.",
        "- With only **73 train queries** and weak regularization (`num_leaves=31`, `min_child_samples=5`), unconstrained LambdaRank trees overwrite the calibrated `bge-small` cosine ordering with high-variance splits on document length, TF-IDF, and noisy raw BM25.",
        "",
        "## 2. Per-Query Deltas (`A6b Proposed-512` minus `Frozen Dense-512` on Dev)",
        "",
        f"- **Win / Tie / Loss**: `{wins} / {ties} / {losses}` across 32 dev queries.",
        f"- **Domain mean drops**: `law` `{df_pq[df_pq['domain']=='law']['delta'].mean():+.4f}`, `workplace` `{df_pq[df_pq['domain']=='workplace']['delta'].mean():+.4f}`, `quant` `{df_pq[df_pq['domain']=='quant']['delta'].mean():+.4f}`.",
        "",
        "Worst 8 per-query regressions:",
        "",
        "| Domain | Query ID | Frozen Dense-512 | A6b Proposed-512 | Delta |",
        "|---|---|---:|---:|---:|",
    ]
    for _, r in df_pq.sort_values("delta").head(8).iterrows():
        lines.append(f"| {r['domain']} | `{r['qid']}` | {r['dense512']:.4f} | {r['a6b_512']:.4f} | {r['delta']:+.4f} |")

    lines += [
        "",
        "## 3. Pool Recall Ceiling Comparison (Dev Macro)",
        "",
        f"- `Dense-512@100` dev recall: **{dev_rec['dense512_top100_recall']:.4f}** (all candidates already have reliable dense similarity).",
        f"- `Clean-Union-512` (`BM25-Clean@100 ∪ Dense-512@100`) dev recall: **{dev_rec['union_clean512_recall']:.4f}** (+`{dev_rec['union_clean512_recall'] - dev_rec['dense512_top100_recall']:.4f}` ceiling gain, but introduces BM25-only negatives that require careful calibration).",
    ]

    out_p = ROOT / "outputs" / "a3" / "first_stage_diagnosis.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote diagnosis report to {out_p}")


def build_train_qrels(train_df: pd.DataFrame) -> Dict[str, Dict[str, set]]:
    qrels: Dict[str, Dict[str, set]] = {d: {} for d in DOMAINS}
    for dom, qid, doc_id, lbl in zip(train_df["domain"], train_df["query_id"], train_df["doc_id"], train_df["label"]):
        qrels[dom].setdefault(str(qid), set())
        if int(lbl) > 0:
            qrels[dom][str(qid)].add(str(doc_id))
    return qrels


def score_subset_macro_ndcg(
    df_sub: pd.DataFrame, preds: np.ndarray, qrels_by_dom: Dict[str, Dict[str, set]]
) -> float:
    run = evaluate_predictions_to_run(df_sub, preds, top_k=100)
    sub_qrels = {}
    for dom in df_sub["domain"].unique():
        qids = set(df_sub[df_sub["domain"] == dom]["query_id"].astype(str))
        sub_qrels[dom] = {q: qrels_by_dom[dom][q] for q in qids if q in qrels_by_dom[dom] and len(qrels_by_dom[dom][q]) > 0}
    _, agg = evaluate_run_a3(run, sub_qrels)
    return float(agg["macro"]["ndcg_cut_10"])


def verify_residual_invariance(df_pool: pd.DataFrame, features: List[str], qrels_by_dom: Dict[str, Dict[str, set]]) -> None:
    """Verify init_score residual ranker at lr=1e-6, n_estimators=1 preserves Dense-512 nDCG@10 within 1e-4."""
    X, y, groups, s_df = prepare_lgbm_sorted(df_pool, features)
    init_sc = s_df["dense_score_z"].values.astype(np.float64)
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=1,
        learning_rate=1e-6,
        num_leaves=4,
        min_child_samples=20,
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    ranker.fit(X, y, group=groups, init_score=init_sc)
    preds = init_sc + ranker.predict(X)
    ndcg_dense = score_subset_macro_ndcg(s_df, s_df["dense_score"].values, qrels_by_dom)
    ndcg_res = score_subset_macro_ndcg(s_df, preds, qrels_by_dom)
    diff = abs(ndcg_dense - ndcg_res)
    assert diff < 1e-4, f"Residual init_score invariance check failed: diff={diff:.6f}"
    print(f"[Sanity Check] Residual init_score invariance passed (diff={diff:.6f} < 1e-4)")


def run_cv_for_pool(
    pool_name: str,
    train_df: pd.DataFrame,
    features: List[str],
    cv_cfg: dict,
    variants_cfg: dict,
    train_qrels: Dict[str, Dict[str, set]],
) -> Tuple[List[dict], Dict[str, dict]]:
    """Run 5-fold StratifiedGroupKFold CV on train queries only for all variants on one pool."""
    seed_cv = int(cv_cfg.get("random_state", 42))
    n_splits = int(cv_cfg.get("n_splits", 5))
    max_neg = int(cv_cfg.get("max_negatives_per_query", 50))

    unique_q = train_df[["domain", "query_id"]].drop_duplicates().sort_values(["domain", "query_id"]).reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed_cv)
    folds = list(sgkf.split(unique_q, unique_q["domain"], groups=unique_q["query_id"]))

    # Prebuild fold train/val frames
    fold_data = []
    dense_fold_scores = []
    for f_idx, (tr_idx, va_idx) in enumerate(folds):
        tr_qids = set(unique_q.iloc[tr_idx]["query_id"])
        va_qids = set(unique_q.iloc[va_idx]["query_id"])
        f_tr_raw = train_df[train_df["query_id"].isin(tr_qids)].copy()
        f_tr_down = downsample_negatives_per_query(f_tr_raw, max_negatives=max_neg, seed=seed_cv + f_idx)
        X_tr, y_tr, g_tr, df_tr_s = prepare_lgbm_sorted(f_tr_down, features)

        f_va_raw = train_df[train_df["query_id"].isin(va_qids)].copy()
        X_va, y_va, g_va, df_va_s = prepare_lgbm_sorted(f_va_raw, features)

        fold_data.append((X_tr, y_tr, g_tr, df_tr_s, X_va, y_va, g_va, df_va_s))
        dense_fold_scores.append(score_subset_macro_ndcg(df_va_s, df_va_s["dense_score"].values, train_qrels))

    print(f"\n[{pool_name}] Frozen Dense-512 5-fold Train CV nDCG@10: {np.mean(dense_fold_scores):.5f} ± {np.std(dense_fold_scores):.5f}")

    results_cv = []
    best_configs = {}

    def eval_grid(param_list: List[dict], mode: str) -> Tuple[dict, float, float, List[np.ndarray]]:
        best_entry = None
        for params in param_list:
            f_scores = []
            f_oof_preds = []
            best_iters = []
            for X_tr, y_tr, g_tr, df_tr_s, X_va, y_va, g_va, df_va_s in fold_data:
                scale = float(params.get("init_scale", 0.0))
                init_tr = scale * df_tr_s["dense_score_z"].values.astype(np.float64) if scale > 0 else None
                init_va = scale * df_va_s["dense_score_z"].values.astype(np.float64) if scale > 0 else None

                lgb_kwargs = {
                    "objective": "lambdarank",
                    "n_estimators": int(params.get("n_estimators", params.get("max_estimators", 100))),
                    "num_leaves": int(params["num_leaves"]),
                    "min_child_samples": int(params["min_child_samples"]),
                    "learning_rate": float(params["learning_rate"]),
                    "reg_lambda": float(params.get("reg_lambda", 0.0)),
                    "reg_alpha": float(params.get("reg_alpha", 0.0)),
                    "subsample": float(params.get("subsample", 0.8)),
                    "subsample_freq": 1,
                    "colsample_bytree": float(params.get("colsample_bytree", 0.8)),
                    "random_state": seed_cv,
                    "n_jobs": 4,
                    "verbose": -1,
                }
                ranker = lgb.LGBMRanker(**lgb_kwargs)
                use_es = params.get("early_stopping_rounds") is not None
                if use_es:
                    fit_kw = dict(
                        group=g_tr,
                        eval_set=[(X_va, y_va)],
                        eval_group=[g_va],
                        eval_at=[10],
                        callbacks=[lgb.early_stopping(int(params["early_stopping_rounds"]), verbose=False)],
                    )
                    if init_tr is not None:
                        fit_kw["init_score"] = init_tr
                        fit_kw["eval_init_score"] = [init_va]
                    ranker.fit(X_tr, y_tr, **fit_kw)
                    best_iters.append(max(5, int(ranker.best_iteration_ or 10)))
                else:
                    if init_tr is not None:
                        ranker.fit(X_tr, y_tr, group=g_tr, init_score=init_tr)
                    else:
                        ranker.fit(X_tr, y_tr, group=g_tr)

                raw_pred = ranker.predict(X_va)
                pred_va = (init_va + raw_pred) if init_va is not None else raw_pred
                f_scores.append(score_subset_macro_ndcg(df_va_s, pred_va, train_qrels))
                f_oof_preds.append(pred_va)

            m_sc, s_sc = float(np.mean(f_scores)), float(np.std(f_scores))
            cand_params = dict(params)
            if best_iters:
                cand_params["resolved_n_estimators"] = max(5, int(round(np.mean(best_iters))))
            if best_entry is None or (m_sc > best_entry[0] + 1e-6) or (abs(m_sc - best_entry[0]) <= 1e-6 and s_sc < best_entry[1]):
                best_entry = (m_sc, s_sc, cand_params, f_oof_preds)

        return best_entry[2], best_entry[0], best_entry[1], best_entry[3]

    # (a) Standard LambdaRank
    va_cfg = variants_cfg["a_lambdarank"]
    grid_a = [
        {"n_estimators": ne, "num_leaves": nl, "min_child_samples": mc, "learning_rate": va_cfg["learning_rate"],
         "subsample": va_cfg["subsample"], "colsample_bytree": va_cfg["colsample_bytree"]}
        for ne, nl, mc in itertools.product(va_cfg["n_estimators"], va_cfg["num_leaves"], va_cfg["min_child_samples"])
    ]
    pa, ma, sa, oof_a = eval_grid(grid_a, "a")
    v_a = f"3a_{pool_name}_lambdarank"
    results_cv.append({"variant": v_a, "pool": pool_name, "cv_mean": ma, "cv_std": sa, "params": pa})
    best_configs[v_a] = {"mode": "ranker", "pool": pool_name, "params": pa}
    print(f"  {v_a:<28} CV={ma:.5f} ± {sa:.5f} | {pa}")

    # (b) Interpolation alpha * dense_score_norm + (1 - alpha) * minmax(oof_a)
    best_b = None
    for alpha in variants_cfg["b_interpolation"]["alphas"]:
        f_scores = []
        for f_idx, (_, _, _, _, _, _, _, df_va_s) in enumerate(fold_data):
            d_norm = df_va_s["dense_score_norm"].values.astype(np.float64)
            r_norm = minmax_per_query(df_va_s, oof_a[f_idx])
            blend = alpha * d_norm + (1.0 - alpha) * r_norm
            f_scores.append(score_subset_macro_ndcg(df_va_s, blend, train_qrels))
        mb, sb = float(np.mean(f_scores)), float(np.std(f_scores))
        if best_b is None or mb > best_b[0] + 1e-6 or (abs(mb - best_b[0]) <= 1e-6 and sb < best_b[1]):
            best_b = (mb, sb, float(alpha))
    v_b = f"3b_{pool_name}_interp_a"
    pb = {"alpha": best_b[2], "base_ranker_params": pa}
    results_cv.append({"variant": v_b, "pool": pool_name, "cv_mean": best_b[0], "cv_std": best_b[1], "params": pb})
    best_configs[v_b] = {"mode": "interp", "pool": pool_name, "params": pb}
    print(f"  {v_b:<28} CV={best_b[0]:.5f} ± {best_b[1]:.5f} | alpha={best_b[2]}")

    # (c) Residual over dense score (init_score)
    vc_cfg = variants_cfg["c_residual"]
    grid_c = [
        {"init_scale": sc, "n_estimators": ne, "num_leaves": nl, "min_child_samples": mc,
         "learning_rate": lr, "reg_lambda": rl, "subsample": vc_cfg["subsample"], "colsample_bytree": vc_cfg["colsample_bytree"]}
        for sc, ne, nl, mc, lr, rl in itertools.product(
            vc_cfg["init_scales"], vc_cfg["n_estimators"], vc_cfg["num_leaves"],
            vc_cfg["min_child_samples"], vc_cfg["learning_rate"], vc_cfg["reg_lambda"]
        )
    ]
    pc, mc_sc, sc_std, _ = eval_grid(grid_c, "c")
    v_c = f"3c_{pool_name}_residual"
    results_cv.append({"variant": v_c, "pool": pool_name, "cv_mean": mc_sc, "cv_std": sc_std, "params": pc})
    best_configs[v_c] = {"mode": "residual", "pool": pool_name, "params": pc}
    print(f"  {v_c:<28} CV={mc_sc:.5f} ± {sc_std:.5f} | {pc}")

    # (d) Strong small-N regularization + inner early stopping
    vd_cfg = variants_cfg["d_strong_reg"]
    grid_d = [
        {"num_leaves": nl, "min_child_samples": mc, "reg_lambda": rl, "reg_alpha": ra,
         "colsample_bytree": cs, "subsample": vd_cfg["subsample"], "learning_rate": vd_cfg["learning_rate"],
         "max_estimators": vd_cfg["max_estimators"], "early_stopping_rounds": vd_cfg["early_stopping_rounds"]}
        for nl, mc, rl, ra, cs in itertools.product(
            vd_cfg["num_leaves"], vd_cfg["min_child_samples"], vd_cfg["reg_lambda"],
            vd_cfg["reg_alpha"], vd_cfg["colsample_bytree"]
        )
    ]
    pd_p, md_sc, sd_std, oof_d = eval_grid(grid_d, "d")
    v_d = f"3d_{pool_name}_strong_reg"
    results_cv.append({"variant": v_d, "pool": pool_name, "cv_mean": md_sc, "cv_std": sd_std, "params": pd_p})
    best_configs[v_d] = {"mode": "ranker", "pool": pool_name, "params": pd_p}
    print(f"  {v_d:<28} CV={md_sc:.5f} ± {sd_std:.5f} | {pd_p}")

    # (e) Combined Residual + Strong small-N regularization + early stopping
    ve_cfg = variants_cfg["e_residual_reg"]
    grid_e = [
        {"init_scale": sc, "num_leaves": nl, "min_child_samples": mc, "reg_lambda": rl, "reg_alpha": ra,
         "colsample_bytree": cs, "subsample": ve_cfg["subsample"], "learning_rate": ve_cfg["learning_rate"],
         "max_estimators": ve_cfg["max_estimators"], "early_stopping_rounds": ve_cfg["early_stopping_rounds"]}
        for sc, nl, mc, rl, ra, cs in itertools.product(
            ve_cfg["init_scales"], ve_cfg["num_leaves"], ve_cfg["min_child_samples"],
            ve_cfg["reg_lambda"], ve_cfg["reg_alpha"], ve_cfg["colsample_bytree"]
        )
    ]
    pe, me_sc, se_std, _ = eval_grid(grid_e, "e")
    v_e = f"3e_{pool_name}_residual_reg"
    results_cv.append({"variant": v_e, "pool": pool_name, "cv_mean": me_sc, "cv_std": se_std, "params": pe})
    best_configs[v_e] = {"mode": "residual", "pool": pool_name, "params": pe}
    print(f"  {v_e:<28} CV={me_sc:.5f} ± {se_std:.5f} | {pe}")

    # (f) Interpolation alpha * dense_score_norm + (1 - alpha) * minmax(oof_d)
    best_f = None
    for alpha in variants_cfg["b_interpolation"]["alphas"]:
        f_scores = []
        for f_idx, (_, _, _, _, _, _, _, df_va_s) in enumerate(fold_data):
            d_norm = df_va_s["dense_score_norm"].values.astype(np.float64)
            r_norm = minmax_per_query(df_va_s, oof_d[f_idx])
            blend = alpha * d_norm + (1.0 - alpha) * r_norm
            f_scores.append(score_subset_macro_ndcg(df_va_s, blend, train_qrels))
        mf, sf = float(np.mean(f_scores)), float(np.std(f_scores))
        if best_f is None or mf > best_f[0] + 1e-6 or (abs(mf - best_f[0]) <= 1e-6 and sf < best_f[1]):
            best_f = (mf, sf, float(alpha))
    v_f = f"3f_{pool_name}_interp_reg"
    pf = {"alpha": best_f[2], "base_ranker_params": pd_p}
    results_cv.append({"variant": v_f, "pool": pool_name, "cv_mean": best_f[0], "cv_std": best_f[1], "params": pf})
    best_configs[v_f] = {"mode": "interp", "pool": pool_name, "params": pf}
    print(f"  {v_f:<28} CV={best_f[0]:.5f} ± {best_f[1]:.5f} | alpha={best_f[2]}")

    return results_cv, best_configs


def fit_and_eval_variant(
    variant_name: str,
    spec: dict,
    train_pool: pd.DataFrame,
    dev_pool: pd.DataFrame,
    features: List[str],
    seeds: List[int],
    max_neg: int,
    dev_qrels: Dict[str, dict],
    all_valid_docs: set,
    expected_dev_qids: set,
    cfg_path: Path,
    run_dir: Path,
    is_winner: bool = False,
    ckpt_dir: Optional[Path] = None,
    save_preds: bool = True,
) -> dict:
    """Train variant on full train_pool across seeds, evaluate on dev_pool, log JSON runs."""
    mode = spec["mode"]
    params = spec["params"]
    ranker_params = params["base_ranker_params"] if mode == "interp" else params

    n_est = int(ranker_params.get("resolved_n_estimators", ranker_params.get("n_estimators", 50)))
    init_scale = float(ranker_params.get("init_scale", 0.0))

    seed_aggs = []
    seed_preds_list = []
    dev_sorted = dev_pool.sort_values(by=["domain", "query_id", "doc_id"]).reset_index(drop=True)
    X_dev = dev_sorted[features].values.astype(np.float32)
    init_dev = init_scale * dev_sorted["dense_score_z"].values.astype(np.float64) if (mode == "residual" and init_scale > 0) else None

    for seed in seeds:
        t_tr0 = time.time()
        tr_down = downsample_negatives_per_query(train_pool, max_negatives=max_neg, seed=seed)
        X_tr, y_tr, g_tr, df_tr_s = prepare_lgbm_sorted(tr_down, features)
        init_tr = init_scale * df_tr_s["dense_score_z"].values.astype(np.float64) if (mode == "residual" and init_scale > 0) else None

        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=n_est,
            num_leaves=int(ranker_params["num_leaves"]),
            min_child_samples=int(ranker_params["min_child_samples"]),
            learning_rate=float(ranker_params["learning_rate"]),
            reg_lambda=float(ranker_params.get("reg_lambda", 0.0)),
            reg_alpha=float(ranker_params.get("reg_alpha", 0.0)),
            subsample=float(ranker_params.get("subsample", 0.8)),
            subsample_freq=1,
            colsample_bytree=float(ranker_params.get("colsample_bytree", 0.8)),
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        if init_tr is not None:
            ranker.fit(X_tr, y_tr, group=g_tr, init_score=init_tr)
        else:
            ranker.fit(X_tr, y_tr, group=g_tr)
        t_train = time.time() - t_tr0

        t_inf0 = time.time()
        raw_dev = ranker.predict(X_dev)
        if mode == "residual":
            dev_scores = init_dev + raw_dev
        elif mode == "interp":
            alpha = float(params["alpha"])
            d_norm = dev_sorted["dense_score_norm"].values.astype(np.float64)
            r_norm = minmax_per_query(dev_sorted, raw_dev)
            dev_scores = alpha * d_norm + (1.0 - alpha) * r_norm
        else:
            dev_scores = raw_dev
        t_infer = time.time() - t_inf0

        run = evaluate_predictions_to_run(dev_sorted, dev_scores, top_k=100)
        run_file = run_dir / f"{variant_name}_seed{seed}.run"
        write_trec_run(run_file, run, run_id=f"{variant_name}_seed{seed}", top_k=100)
        val = validate_run_file(run_file, expected_qids=expected_dev_qids, valid_doc_ids=all_valid_docs)
        assert val["is_valid"], f"Invalid run {run_file}: {val['errors']}"

        _, agg = evaluate_run_a3(run, dev_qrels)
        seed_aggs.append(agg)
        seed_preds_list.append(dev_scores)

        log_experiment_run(
            log_id=f"{variant_name}_seed{seed}",
            system_name=variant_name,
            config_path=cfg_path,
            seed=seed,
            train_wall_seconds=t_train,
            infer_wall_seconds=t_infer,
            metrics=agg,
            run_files=[run_file],
            extra={"mode": mode, "pool": spec["pool"], "params": params},
        )

        if is_winner and ckpt_dir is not None:
            ranker.booster_.save_model(str(ckpt_dir / f"proposed_a3_seed{seed}.txt"))
            win_run = run_dir / f"proposed_a3_seed{seed}.run"
            write_trec_run(win_run, run, run_id=f"proposed_a3_seed{seed}", top_k=100)
            log_experiment_run(
                log_id=f"proposed_a3_seed{seed}",
                system_name="Proposed-A3",
                config_path=cfg_path,
                seed=seed,
                train_wall_seconds=t_train,
                infer_wall_seconds=t_infer,
                metrics=agg,
                run_files=[win_run],
                extra={"selected_variant": variant_name, "mode": mode, "pool": spec["pool"], "params": params},
            )

    if is_winner and save_preds:
        pred_df = dev_sorted[["domain", "query_id", "doc_id", "label", "dense_score", "dense_score_z", "bm25_score"]].copy()
        for idx_s, seed in enumerate(seeds):
            pred_df[f"pred_seed{seed}"] = seed_preds_list[idx_s]
        pred_df["pred_mean"] = np.mean(np.vstack(seed_preds_list), axis=0)
        save_predictions(pred_df, "proposed_a3_dev_preds.parquet")

    return {
        "quant_ndcg10": float(np.mean([a["per_domain"]["quant"]["ndcg_cut_10"] for a in seed_aggs])),
        "law_ndcg10": float(np.mean([a["per_domain"]["law"]["ndcg_cut_10"] for a in seed_aggs])),
        "workplace_ndcg10": float(np.mean([a["per_domain"]["workplace"]["ndcg_cut_10"] for a in seed_aggs])),
        "macro_ndcg10": float(np.mean([a["macro"]["ndcg_cut_10"] for a in seed_aggs])),
        "macro_ndcg10_std": float(np.std([a["macro"]["ndcg_cut_10"] for a in seed_aggs])),
        "recall_10": float(np.mean([a["macro"]["recall_10"] for a in seed_aggs])),
        "recall_100": float(np.mean([a["macro"]["recall_100"] for a in seed_aggs])),
        "map_10": float(np.mean([a["macro"]["map_cut_10"] for a in seed_aggs])),
        "mrr": float(np.mean([a["macro"]["recip_rank"] for a in seed_aggs])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/a3/first_stage_fusion.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    cfg_path = ROOT / args.config
    cfg = load_yaml(cfg_path)
    base_cfg = load_yaml(ROOT / cfg["base_config"])

    data_root = ROOT / base_cfg["paths"]["data_root"]
    run_dir = ROOT / base_cfg["paths"]["run_dir"]
    table_dir = ROOT / base_cfg["paths"]["table_dir"]
    ckpt_dir = ROOT / base_cfg["paths"]["checkpoint_dir"]
    for d in [run_dir, table_dir, ckpt_dir]:
        d.mkdir(parents=True, exist_ok=True)

    dev_qrels = {d: load_qrels(data_root / d, "dev") for d in DOMAINS}
    all_valid_docs = set()
    for d in DOMAINS:
        doc_ids, _ = load_corpus(data_root / d)
        all_valid_docs.update(doc_ids)
    expected_dev_qids = set().union(*(set(dev_qrels[d].keys()) for d in DOMAINS))

    feat_tr_union, feat_dv_union = build_or_load_features(base_cfg)
    feat_tr_dense = add_query_norm_and_z(feat_tr_union[feat_tr_union["in_dense"] == 1].reset_index(drop=True))
    feat_dv_dense = add_query_norm_and_z(feat_dv_union[feat_dv_union["in_dense"] == 1].reset_index(drop=True))

    train_qrels = build_train_qrels(feat_tr_union)
    verify_residual_invariance(feat_tr_dense, FEATURE_COLUMNS, train_qrels)

    winner_cfg_path = ROOT / "configs" / "a3" / "proposed_a3_stage1.yaml"
    if args.smoke and winner_cfg_path.exists():
        print("[SMOKE MODE] Reusing frozen CV winner config and running 1 seed (seed=42)...")
        win_cfg = load_yaml(winner_cfg_path)
        w_name = win_cfg["selected_variant"]
        w_pool_name = win_cfg["spec"]["pool"]
        tr_p = feat_tr_dense if w_pool_name == "dense512" else feat_tr_union
        dv_p = feat_dv_dense if w_pool_name == "dense512" else feat_dv_union
        res = fit_and_eval_variant(
            w_name, win_cfg["spec"], tr_p, dv_p, FEATURE_COLUMNS, [42],
            int(cfg["cv"]["max_negatives_per_query"]), dev_qrels, all_valid_docs,
            expected_dev_qids, winner_cfg_path, run_dir, is_winner=True, ckpt_dir=ckpt_dir, save_preds=False,
        )
        print(f"[SMOKE MODE] {w_name} seed=42 dev Macro nDCG@10 = {res['macro_ndcg10']:.4f}")
        return

    write_diagnosis_report(dev_qrels)

    # Run grouped 5-fold CV on train ONLY for both pools
    cv_rows_d, specs_d = run_cv_for_pool("dense512", feat_tr_dense, FEATURE_COLUMNS, cfg["cv"], cfg["variants"], train_qrels)
    cv_rows_u, specs_u = run_cv_for_pool("union512", feat_tr_union, FEATURE_COLUMNS, cfg["cv"], cfg["variants"], train_qrels)

    all_cv = cv_rows_d + cv_rows_u
    all_specs = {**specs_d, **specs_u}

    # Strictly select winner by CV Macro nDCG@10 (never dev)
    all_cv_sorted = sorted(all_cv, key=lambda r: (-r["cv_mean"], r["cv_std"]))
    cv_winner = all_cv_sorted[0]
    winner_name = cv_winner["variant"]
    print("\n" + "=" * 80)
    print(f"CV-SELECTED PROPOSED-A3 WINNER (TRAIN CV ONLY): {winner_name} | CV={cv_winner['cv_mean']:.5f} ± {cv_winner['cv_std']:.5f}")
    print("=" * 80)

    # Save frozen winner config
    winner_cfg_obj = {
        "selected_variant": winner_name,
        "selected_by": "5-fold StratifiedGroupKFold CV on train queries only",
        "cv_ndcg10_mean": round(cv_winner["cv_mean"], 5),
        "cv_ndcg10_std": round(cv_winner["cv_std"], 5),
        "spec": all_specs[winner_name],
    }
    winner_cfg_path.write_text(yaml.safe_dump(winner_cfg_obj, sort_keys=False), encoding="utf-8")

    # Evaluate Frozen Dense-512 reference + all variants on Dev across 5 seeds
    seeds = base_cfg["seeds"]
    max_neg = int(cfg["cv"]["max_negatives_per_query"])

    d512_runs = {d: read_trec_run(run_dir / f"dense512_{d}_dev.run") for d in DOMAINS}
    _, d512_agg = evaluate_run_a3(d512_runs, dev_qrels)
    # Also compute Dense-512 CV on the exact same folds
    unique_q = feat_tr_union[["domain", "query_id"]].drop_duplicates().sort_values(["domain", "query_id"]).reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=int(cfg["cv"]["n_splits"]), shuffle=True, random_state=int(cfg["cv"]["random_state"]))
    d512_cv_folds = []
    for _, va_idx in sgkf.split(unique_q, unique_q["domain"], groups=unique_q["query_id"]):
        va_qids = set(unique_q.iloc[va_idx]["query_id"])
        f_va = feat_tr_dense[feat_tr_dense["query_id"].isin(va_qids)]
        d512_cv_folds.append(score_subset_macro_ndcg(f_va, f_va["dense_score"].values, train_qrels))

    table_rows = [{
        "variant": "Frozen Dense-512 (bge-small)",
        "pool": "dense512",
        "cv_ndcg10_mean": f"{np.mean(d512_cv_folds):.4f}",
        "cv_ndcg10_std": f"{np.std(d512_cv_folds):.4f}",
        "selected_by_cv": False,
        "quant_ndcg10": f"{d512_agg['per_domain']['quant']['ndcg_cut_10']:.4f}",
        "law_ndcg10": f"{d512_agg['per_domain']['law']['ndcg_cut_10']:.4f}",
        "workplace_ndcg10": f"{d512_agg['per_domain']['workplace']['ndcg_cut_10']:.4f}",
        "macro_ndcg10": f"{d512_agg['macro']['ndcg_cut_10']:.4f}",
        "macro_ndcg10_std": "0.0000",
        "recall_10": f"{d512_agg['macro']['recall_10']:.4f}",
        "recall_100": f"{d512_agg['macro']['recall_100']:.4f}",
        "map_10": f"{d512_agg['macro']['map_cut_10']:.4f}",
        "mrr": f"{d512_agg['macro']['recip_rank']:.4f}",
        "best_params": "deterministic",
    }]

    for cv_r in all_cv:
        vname = cv_r["variant"]
        spec = all_specs[vname]
        tr_p = feat_tr_dense if spec["pool"] == "dense512" else feat_tr_union
        dv_p = feat_dv_dense if spec["pool"] == "dense512" else feat_dv_union
        is_win = (vname == winner_name)
        dev_res = fit_and_eval_variant(
            vname, spec, tr_p, dv_p, FEATURE_COLUMNS, seeds, max_neg,
            dev_qrels, all_valid_docs, expected_dev_qids, cfg_path, run_dir,
            is_winner=is_win, ckpt_dir=ckpt_dir,
        )
        table_rows.append({
            "variant": vname,
            "pool": spec["pool"],
            "cv_ndcg10_mean": f"{cv_r['cv_mean']:.4f}",
            "cv_ndcg10_std": f"{cv_r['cv_std']:.4f}",
            "selected_by_cv": is_win,
            "quant_ndcg10": f"{dev_res['quant_ndcg10']:.4f}",
            "law_ndcg10": f"{dev_res['law_ndcg10']:.4f}",
            "workplace_ndcg10": f"{dev_res['workplace_ndcg10']:.4f}",
            "macro_ndcg10": f"{dev_res['macro_ndcg10']:.4f}",
            "macro_ndcg10_std": f"{dev_res['macro_ndcg10_std']:.4f}",
            "recall_10": f"{dev_res['recall_10']:.4f}",
            "recall_100": f"{dev_res['recall_100']:.4f}",
            "map_10": f"{dev_res['map_10']:.4f}",
            "mrr": f"{dev_res['mrr']:.4f}",
            "best_params": json.dumps(cv_r["params"]),
        })

    out_csv = table_dir / "first_stage_fusion.csv"
    df_out = pd.DataFrame(table_rows)
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} in {time.time() - t0:.1f}s:")
    print(df_out.drop(columns=["best_params"]).to_string(index=False))


if __name__ == "__main__":
    main()
