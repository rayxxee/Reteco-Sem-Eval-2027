"""
src/a3/cross_encoder.py
Cross-encoder reranking of Dense-512 top-k (k in {20, 30, 50}) on CPU
with batching, on-disk caching, latency logging, and LambdaRank fusion.

Outputs:
  data/processed/a3/ce_cache/{slug}_{split}_top50.parquet
  data/processed/a3/ce_cache/{slug}_{split}_timing.json
  data/processed/a3/features_dense512_ce_{train,dev}.parquet
  outputs/a3/runs/ce_*.run
  outputs/a3/logs/ce_*.json
  outputs/a3/tables/cross_encoder.csv
"""
import argparse
import itertools
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sentence_transformers import CrossEncoder
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_qrels, load_queries_1a
from src.a2.eval_utils import validate_run_file, write_trec_run
from src.a2.features_a2 import FEATURE_COLUMNS
from src.a2.rerank_a2 import downsample_negatives_per_query, evaluate_predictions_to_run
from src.a3.experiment_logger import evaluate_run_a3, log_experiment_run
from src.a3.first_stage_fusion import (
    add_query_norm_and_z,
    build_train_qrels,
    load_yaml,
    minmax_per_query,
    prepare_lgbm_sorted,
    score_subset_macro_ndcg,
)

DOMAINS = ["quant", "law", "workplace"]
HTML_TAG_RE = re.compile(r"<[^>]+>")


def clean_text(text: str, max_chars: int = 4000) -> str:
    s = HTML_TAG_RE.sub(" ", text or "")
    s = " ".join(s.split())
    return s[:max_chars]


def load_text_lookup(data_root: Path, needed_doc_ids: set) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Load stripped query and candidate document texts for all 3 domains."""
    q_map: Dict[str, str] = {}
    d_map: Dict[str, str] = {}
    for dom in DOMAINS:
        d_dir = data_root / dom
        for q in load_queries_1a(d_dir, "train") + load_queries_1a(d_dir, "dev"):
            q_map[str(q["id"])] = clean_text(q["query"])
        doc_ids, doc_texts = load_corpus(d_dir)
        for did, txt in zip(doc_ids, doc_texts):
            if did in needed_doc_ids:
                d_map[did] = clean_text(txt)
    return q_map, d_map


def score_or_load_ce(
    slug: str,
    hf_name: str,
    batch_size: int,
    max_length: int,
    split: str,
    df_top50: pd.DataFrame,
    q_map: Dict[str, str],
    d_map: Dict[str, str],
    cache_dir: Path,
) -> Tuple[pd.DataFrame, dict]:
    """Score top-50 pairs with CrossEncoder on CPU or load cached parquet + timing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pq_path = cache_dir / f"{slug}_{split}_top50.parquet"
    tm_path = cache_dir / f"{slug}_{split}_timing.json"

    if pq_path.exists() and tm_path.exists():
        print(f"  [Cache Hit] {pq_path.name}")
        return pd.read_parquet(pq_path), json.loads(tm_path.read_text(encoding="utf-8"))

    n_queries = int(df_top50["query_id"].nunique())
    n_pairs = len(df_top50)
    print(f"  [CPU Scoring] {slug} ({hf_name}) on {split}: {n_pairs} pairs ({n_queries} queries), bs={batch_size}...")

    t0 = time.perf_counter()
    model = CrossEncoder(hf_name, max_length=max_length, device="cpu")
    t_load = time.perf_counter() - t0

    pairs = [(q_map[str(qid)], d_map[str(did)]) for qid, did in zip(df_top50["query_id"], df_top50["doc_id"])]
    t1 = time.perf_counter()
    raw_scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    t_infer = time.perf_counter() - t1

    raw_scores = np.asarray(raw_scores, dtype=np.float32).ravel()
    out_df = df_top50[["domain", "query_id", "doc_id", "dense_rank", "dense_score", "label"]].copy()
    out_df["ce_score"] = raw_scores
    out_df.to_parquet(pq_path, index=False)

    timing = {
        "slug": slug,
        "hf_name": hf_name,
        "split": split,
        "n_queries": n_queries,
        "n_pairs": n_pairs,
        "batch_size": batch_size,
        "max_length": max_length,
        "load_seconds": round(float(t_load), 3),
        "total_cpu_seconds": round(float(t_infer), 3),
        "latency_ms_per_query": round(float(t_infer * 1000.0 / max(n_queries, 1)), 2),
        "ms_per_pair": round(float(t_infer * 1000.0 / max(n_pairs, 1)), 2),
    }
    tm_path.write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(f"    -> Done in {t_infer:.2f}s ({timing['latency_ms_per_query']:.1f} ms/query, {timing['ms_per_pair']:.2f} ms/pair)")
    return out_df, timing


def build_topk_rerank_run(
    df_dense100: pd.DataFrame,
    ce_scores_df: pd.DataFrame,
    top_k: int,
) -> Dict[str, List[Tuple[str, float]]]:
    """Rerank top-k Dense-512 candidates by CE score; append k+1..100 in Dense-512 order."""
    merged = df_dense100.merge(
        ce_scores_df[["domain", "query_id", "doc_id", "ce_score"]],
        on=["domain", "query_id", "doc_id"],
        how="left",
    )
    run: Dict[str, List[Tuple[str, float]]] = {}
    for qid, group in merged.groupby("query_id", sort=False):
        g_top = group[group["dense_rank"] <= top_k].copy()
        g_rest = group[group["dense_rank"] > top_k].sort_values("dense_rank", ascending=True)

        g_top = g_top.sort_values(by=["ce_score", "dense_rank"], ascending=[False, True])
        min_ce = float(g_top["ce_score"].min()) if len(g_top) else 0.0

        items: List[Tuple[str, float]] = [
            (str(r["doc_id"]), float(r["ce_score"])) for _, r in g_top.iterrows()
        ]
        for idx, (_, r) in enumerate(g_rest.iterrows(), start=1):
            items.append((str(r["doc_id"]), min_ce - 1.0 - 0.001 * idx))
        run[str(qid)] = items[:100]
    return run


def merge_ce_features(df_dense: pd.DataFrame, ce_df: pd.DataFrame, slug: str) -> pd.DataFrame:
    """Merge CE top-50 scores onto top-100 dense table with per-query norm & z-score."""
    col = f"ce_{slug}_score"
    in_col = f"in_ce_{slug}_top50"
    norm_col = f"ce_{slug}_norm"
    z_col = f"ce_{slug}_z"

    sub = ce_df[["domain", "query_id", "doc_id", "ce_score"]].rename(columns={"ce_score": col})
    out = df_dense.merge(sub, on=["domain", "query_id", "doc_id"], how="left")
    out[in_col] = (~out[col].isna()).astype(np.float32)

    norms = np.zeros(len(out), dtype=np.float32)
    zs = np.zeros(len(out), dtype=np.float32)
    filled = np.zeros(len(out), dtype=np.float32)

    for _, idx in out.groupby(["domain", "query_id"], sort=False).groups.items():
        pos = np.asarray(list(idx))
        vals = out.loc[pos, col].values.astype(np.float64)
        valid = ~np.isnan(vals)
        min_v = float(np.nanmin(vals)) if valid.any() else 0.0
        vals_filled = np.where(valid, vals, min_v - 1.0)
        filled[pos] = vals_filled.astype(np.float32)

        vmin, vmax = vals_filled.min(), vals_filled.max()
        norms[pos] = ((vals_filled - vmin) / (vmax - vmin) if (vmax - vmin) > 1e-9 else 0.0).astype(np.float32)
        zs[pos] = ((vals_filled - vals_filled.mean()) / (vals_filled.std() + 1e-6)).astype(np.float32)

    out[col] = filled
    out[norm_col] = norms
    out[z_col] = zs
    return out


def cv_and_eval_fusion(
    name: str,
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    features: List[str],
    cv_cfg: dict,
    seeds: List[int],
    train_qrels: Dict[str, dict],
    dev_qrels: Dict[str, dict],
    all_valid_docs: set,
    expected_dev_qids: set,
    cfg_path: Path,
    run_dir: Path,
    init_col: Optional[str] = None,
) -> dict:
    """5-fold train CV + 5-seed dev evaluation for CE-fused LambdaRank."""
    seed_cv = int(cv_cfg["random_state"])
    n_splits = int(cv_cfg["n_splits"])
    max_neg = int(cv_cfg["max_negatives_per_query"])

    unique_q = train_df[["domain", "query_id"]].drop_duplicates().sort_values(["domain", "query_id"]).reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed_cv)
    folds = list(sgkf.split(unique_q, unique_q["domain"], groups=unique_q["query_id"]))

    fold_data = []
    for f_idx, (tr_idx, va_idx) in enumerate(folds):
        tr_q = set(unique_q.iloc[tr_idx]["query_id"])
        va_q = set(unique_q.iloc[va_idx]["query_id"])
        f_tr = downsample_negatives_per_query(train_df[train_df["query_id"].isin(tr_q)].copy(), max_negatives=max_neg, seed=seed_cv + f_idx)
        f_va = train_df[train_df["query_id"].isin(va_q)].copy()
        fold_data.append((*prepare_lgbm_sorted(f_tr, features), *prepare_lgbm_sorted(f_va, features)))

    scales = cv_cfg["init_scales"] if init_col else [0.0]
    best = None
    for sc, ne, nl, mc in itertools.product(
        scales, cv_cfg["n_estimators_grid"], cv_cfg["num_leaves_grid"], cv_cfg["min_child_samples_grid"]
    ):
        f_scores = []
        for X_tr, y_tr, g_tr, df_tr_s, X_va, y_va, g_va, df_va_s in fold_data:
            init_tr = float(sc) * df_tr_s[init_col].values.astype(np.float64) if init_col else None
            init_va = float(sc) * df_va_s[init_col].values.astype(np.float64) if init_col else None
            ranker = lgb.LGBMRanker(
                objective="lambdarank",
                n_estimators=int(ne),
                num_leaves=int(nl),
                min_child_samples=int(mc),
                learning_rate=float(cv_cfg["learning_rate"]),
                reg_lambda=float(cv_cfg["reg_lambda"]),
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                random_state=seed_cv,
                n_jobs=4,
                verbose=-1,
            )
            if init_tr is not None:
                ranker.fit(X_tr, y_tr, group=g_tr, init_score=init_tr)
                pred_va = init_va + ranker.predict(X_va)
            else:
                ranker.fit(X_tr, y_tr, group=g_tr)
                pred_va = ranker.predict(X_va)
            f_scores.append(score_subset_macro_ndcg(df_va_s, pred_va, train_qrels))
        m_sc, s_sc = float(np.mean(f_scores)), float(np.std(f_scores))
        if best is None or m_sc > best[0] + 1e-6 or (abs(m_sc - best[0]) <= 1e-6 and s_sc < best[1]):
            best = (m_sc, s_sc, {"init_scale": sc, "n_estimators": ne, "num_leaves": nl, "min_child_samples": mc})

    cv_mean, cv_std, bp = best
    dev_sorted = dev_df.sort_values(by=["domain", "query_id", "doc_id"]).reset_index(drop=True)
    X_dev = dev_sorted[features].values.astype(np.float32)
    init_dev = float(bp["init_scale"]) * dev_sorted[init_col].values.astype(np.float64) if init_col else None

    seed_aggs = []
    for seed in seeds:
        t_tr0 = time.perf_counter()
        tr_down = downsample_negatives_per_query(train_df, max_negatives=max_neg, seed=seed)
        X_tr, y_tr, g_tr, df_tr_s = prepare_lgbm_sorted(tr_down, features)
        init_tr = float(bp["init_scale"]) * df_tr_s[init_col].values.astype(np.float64) if init_col else None
        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=int(bp["n_estimators"]),
            num_leaves=int(bp["num_leaves"]),
            min_child_samples=int(bp["min_child_samples"]),
            learning_rate=float(cv_cfg["learning_rate"]),
            reg_lambda=float(cv_cfg["reg_lambda"]),
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        if init_tr is not None:
            ranker.fit(X_tr, y_tr, group=g_tr, init_score=init_tr)
        else:
            ranker.fit(X_tr, y_tr, group=g_tr)
        t_train = time.perf_counter() - t_tr0

        t_inf0 = time.perf_counter()
        raw_dev = ranker.predict(X_dev)
        dev_scores = (init_dev + raw_dev) if init_dev is not None else raw_dev
        t_infer = time.perf_counter() - t_inf0

        run = evaluate_predictions_to_run(dev_sorted, dev_scores, top_k=100)
        rf = run_dir / f"{name}_seed{seed}.run"
        write_trec_run(rf, run, run_id=f"{name}_seed{seed}", top_k=100)
        val = validate_run_file(rf, expected_qids=expected_dev_qids, valid_doc_ids=all_valid_docs)
        assert val["is_valid"], f"Invalid run {rf}: {val['errors']}"

        _, agg = evaluate_run_a3(run, dev_qrels)
        seed_aggs.append(agg)
        log_experiment_run(
            log_id=f"{name}_seed{seed}",
            system_name=name,
            config_path=cfg_path,
            seed=seed,
            train_wall_seconds=t_train,
            infer_wall_seconds=t_infer,
            metrics=agg,
            run_files=[rf],
            extra={"best_params": bp, "cv_ndcg10": round(cv_mean, 5)},
        )

    return {
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "params": bp,
        "quant_ndcg10": float(np.mean([a["per_domain"]["quant"]["ndcg_cut_10"] for a in seed_aggs])),
        "law_ndcg10": float(np.mean([a["per_domain"]["law"]["ndcg_cut_10"] for a in seed_aggs])),
        "workplace_ndcg10": float(np.mean([a["per_domain"]["workplace"]["ndcg_cut_10"] for a in seed_aggs])),
        "macro_ndcg10": float(np.mean([a["macro"]["ndcg_cut_10"] for a in seed_aggs])),
        "macro_std": float(np.std([a["macro"]["ndcg_cut_10"] for a in seed_aggs])),
        "recall_10": float(np.mean([a["macro"]["recall_10"] for a in seed_aggs])),
        "recall_100": float(np.mean([a["macro"]["recall_100"] for a in seed_aggs])),
        "map_10": float(np.mean([a["macro"]["map_cut_10"] for a in seed_aggs])),
        "mrr": float(np.mean([a["macro"]["recip_rank"] for a in seed_aggs])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/a3/cross_encoder.yaml")
    args = parser.parse_args()

    cfg_path = ROOT / args.config
    cfg = load_yaml(cfg_path)
    base_cfg = load_yaml(ROOT / cfg["base_config"])

    data_root = ROOT / base_cfg["paths"]["data_root"]
    proc_dir = ROOT / base_cfg["paths"]["processed_dir"]
    run_dir = ROOT / base_cfg["paths"]["run_dir"]
    table_dir = ROOT / base_cfg["paths"]["table_dir"]
    cache_dir = ROOT / cfg["cache_dir"]

    feat_tr = pd.read_parquet(proc_dir / "features_clean512_train.parquet")
    feat_dv = pd.read_parquet(proc_dir / "features_clean512_dev.parquet")
    tr_d100 = add_query_norm_and_z(feat_tr[feat_tr["in_dense"] == 1].reset_index(drop=True))
    dv_d100 = add_query_norm_and_z(feat_dv[feat_dv["in_dense"] == 1].reset_index(drop=True))

    tr_top50 = tr_d100[tr_d100["dense_rank"] <= 50].reset_index(drop=True)
    dv_top50 = dv_d100[dv_d100["dense_rank"] <= 50].reset_index(drop=True)

    needed_docs = set(tr_top50["doc_id"]) | set(dv_top50["doc_id"])
    q_map, d_map = load_text_lookup(data_root, needed_docs)

    dev_qrels = {d: load_qrels(data_root / d, "dev") for d in DOMAINS}
    all_valid_docs = set()
    for d in DOMAINS:
        doc_ids, _ = load_corpus(data_root / d)
        all_valid_docs.update(doc_ids)
    expected_dev_qids = set().union(*(set(dev_qrels[d].keys()) for d in DOMAINS))

    ce_cache_dfs: Dict[str, Dict[str, pd.DataFrame]] = {}
    ce_timings: Dict[str, Dict[str, dict]] = {}
    table_rows = []

    # Score dev first, then train, for each CE model
    for slug, m_cfg in cfg["models"].items():
        ce_cache_dfs[slug] = {}
        ce_timings[slug] = {}
        for split, df_50 in [("dev", dv_top50), ("train", tr_top50)]:
            ce_df, tm = score_or_load_ce(
                slug=slug,
                hf_name=m_cfg["hf_name"],
                batch_size=int(m_cfg["batch_size"]),
                max_length=int(cfg["max_length"]),
                split=split,
                df_top50=df_50,
                q_map=q_map,
                d_map=d_map,
                cache_dir=cache_dir,
            )
            ce_cache_dfs[slug][split] = ce_df
            ce_timings[slug][split] = tm

        # Evaluate standalone top-k in {20, 30, 50}
        dev_tm = ce_timings[slug]["dev"]
        for k in cfg["top_ks"]:
            run = build_topk_rerank_run(dv_d100, ce_cache_dfs[slug]["dev"], top_k=int(k))
            rf = run_dir / f"ce_{slug}_k{k}_dev.run"
            write_trec_run(rf, run, run_id=f"ce_{slug}_k{k}", top_k=100)
            val = validate_run_file(rf, expected_qids=expected_dev_qids, valid_doc_ids=all_valid_docs)
            assert val["is_valid"], f"Invalid CE run {rf}: {val['errors']}"

            _, agg = evaluate_run_a3(run, dev_qrels)
            # Latency scales linearly with k / 50 pairs
            est_total_s = round(dev_tm["total_cpu_seconds"] * (float(k) / 50.0), 3)
            est_ms_q = round(dev_tm["latency_ms_per_query"] * (float(k) / 50.0), 2)

            log_experiment_run(
                log_id=f"ce_{slug}_k{k}_dev",
                system_name=f"CE_{slug}_top{k}",
                config_path=cfg_path,
                seed="deterministic",
                train_wall_seconds=0.0,
                infer_wall_seconds=est_total_s,
                metrics=agg,
                run_files=[rf],
                extra={"model": m_cfg["hf_name"], "top_k": k, "latency_ms_per_query": est_ms_q, "top50_timing": dev_tm},
            )

            table_rows.append({
                "system": f"CE ({slug}) top-{k}",
                "model": m_cfg["hf_name"],
                "top_k": k,
                "cv_ndcg10": "N/A",
                "quant_ndcg10": f"{agg['per_domain']['quant']['ndcg_cut_10']:.4f}",
                "law_ndcg10": f"{agg['per_domain']['law']['ndcg_cut_10']:.4f}",
                "workplace_ndcg10": f"{agg['per_domain']['workplace']['ndcg_cut_10']:.4f}",
                "macro_ndcg10": f"{agg['macro']['ndcg_cut_10']:.4f}",
                "macro_std": "0.0000",
                "recall_10": f"{agg['macro']['recall_10']:.4f}",
                "recall_100": f"{agg['macro']['recall_100']:.4f}",
                "map_10": f"{agg['macro']['map_cut_10']:.4f}",
                "mrr": f"{agg['macro']['recip_rank']:.4f}",
                "latency_ms_per_query": est_ms_q,
                "total_cpu_seconds": est_total_s,
            })

    # Merge CE scores onto dense512 top-100 tables for LambdaRank fusion & Prompt 9 ablations
    tr_ce = tr_d100.copy()
    dv_ce = dv_d100.copy()
    for slug in cfg["models"]:
        tr_ce = merge_ce_features(tr_ce, ce_cache_dfs[slug]["train"], slug)
        dv_ce = merge_ce_features(dv_ce, ce_cache_dfs[slug]["dev"], slug)

    tr_ce.to_parquet(proc_dir / "features_dense512_ce_train.parquet", index=False)
    dv_ce.to_parquet(proc_dir / "features_dense512_ce_dev.parquet", index=False)

    train_qrels = build_train_qrels(tr_ce)
    minilm_cols = ["ce_minilm_score", "ce_minilm_norm", "ce_minilm_z", "in_ce_minilm_top50"]
    bge_cols = ["ce_bge_reranker_score", "ce_bge_reranker_norm", "ce_bge_reranker_z", "in_ce_bge_reranker_top50"]

    # Deterministic interpolation: alpha * ce_bge_reranker_norm + (1 - alpha) * dense_score_norm
    unique_q = tr_ce[["domain", "query_id"]].drop_duplicates().sort_values(["domain", "query_id"]).reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=int(cfg["cv"]["n_splits"]), shuffle=True, random_state=int(cfg["cv"]["random_state"]))
    best_alpha, best_cv_b = 1.0, -1.0
    for alpha in cfg["cv"]["alphas"]:
        f_sc = []
        for _, va_idx in sgkf.split(unique_q, unique_q["domain"], groups=unique_q["query_id"]):
            va_q = set(unique_q.iloc[va_idx]["query_id"])
            f_va = tr_ce[tr_ce["query_id"].isin(va_q)]
            blend = alpha * f_va["ce_bge_reranker_norm"].values + (1.0 - alpha) * f_va["dense_score_norm"].values
            f_sc.append(score_subset_macro_ndcg(f_va, blend, train_qrels))
        m_sc = float(np.mean(f_sc))
        if m_sc > best_cv_b + 1e-6:
            best_cv_b = m_sc
            best_alpha = float(alpha)

    blend_dev = best_alpha * dv_ce["ce_bge_reranker_norm"].values + (1.0 - best_alpha) * dv_ce["dense_score_norm"].values
    blend_run = evaluate_predictions_to_run(dv_ce, blend_dev, top_k=100)
    blend_rf = run_dir / "ce_bge_dense_interp_dev.run"
    write_trec_run(blend_rf, blend_run, run_id="ce_bge_dense_interp", top_k=100)
    val_b = validate_run_file(blend_rf, expected_qids=expected_dev_qids, valid_doc_ids=all_valid_docs)
    assert val_b["is_valid"], f"Invalid blend run: {val_b['errors']}"
    _, agg_b = evaluate_run_a3(blend_run, dev_qrels)
    bge_dev_tm = ce_timings["bge_reranker"]["dev"]
    log_experiment_run(
        log_id="ce_bge_dense_interp_dev",
        system_name="CE_bge_dense_interp",
        config_path=cfg_path,
        seed="deterministic",
        train_wall_seconds=0.0,
        infer_wall_seconds=bge_dev_tm["total_cpu_seconds"],
        metrics=agg_b,
        run_files=[blend_rf],
        extra={"alpha": best_alpha, "cv_ndcg10": round(best_cv_b, 5)},
    )
    table_rows.append({
        "system": f"CE (bge) + Dense-512 Interp (alpha={best_alpha})",
        "model": cfg["models"]["bge_reranker"]["hf_name"],
        "top_k": 50,
        "cv_ndcg10": f"{best_cv_b:.4f}",
        "quant_ndcg10": f"{agg_b['per_domain']['quant']['ndcg_cut_10']:.4f}",
        "law_ndcg10": f"{agg_b['per_domain']['law']['ndcg_cut_10']:.4f}",
        "workplace_ndcg10": f"{agg_b['per_domain']['workplace']['ndcg_cut_10']:.4f}",
        "macro_ndcg10": f"{agg_b['macro']['ndcg_cut_10']:.4f}",
        "macro_std": "0.0000",
        "recall_10": f"{agg_b['macro']['recall_10']:.4f}",
        "recall_100": f"{agg_b['macro']['recall_100']:.4f}",
        "map_10": f"{agg_b['macro']['map_cut_10']:.4f}",
        "mrr": f"{agg_b['macro']['recip_rank']:.4f}",
        "latency_ms_per_query": bge_dev_tm["latency_ms_per_query"],
        "total_cpu_seconds": bge_dev_tm["total_cpu_seconds"],
    })

    # LambdaRank + CE fusion variants (5 seeds)
    seeds = base_cfg["seeds"]
    fusion_specs = [
        ("ce_minilm_lambdarank", "LambdaRank + MiniLM CE", cfg["models"]["minilm"]["hf_name"], FEATURE_COLUMNS + minilm_cols, None, ce_timings["minilm"]["dev"]),
        ("ce_bge_lambdarank", "LambdaRank + BGE CE", cfg["models"]["bge_reranker"]["hf_name"], FEATURE_COLUMNS + bge_cols, None, bge_dev_tm),
        ("ce_both_lambdarank", "LambdaRank + Both CE", "MiniLM + BGE-reranker", FEATURE_COLUMNS + minilm_cols + bge_cols, None, {
            "latency_ms_per_query": round(ce_timings["minilm"]["dev"]["latency_ms_per_query"] + bge_dev_tm["latency_ms_per_query"], 2),
            "total_cpu_seconds": round(ce_timings["minilm"]["dev"]["total_cpu_seconds"] + bge_dev_tm["total_cpu_seconds"], 3),
        }),
        ("ce_bge_residual_lambdarank", "Residual LambdaRank (init=BGE CE)", cfg["models"]["bge_reranker"]["hf_name"], FEATURE_COLUMNS + bge_cols, "ce_bge_reranker_z", bge_dev_tm),
    ]

    for sys_id, label, model_name, feats, init_col, tm_ref in fusion_specs:
        res = cv_and_eval_fusion(
            sys_id, tr_ce, dv_ce, feats, cfg["cv"], seeds, train_qrels, dev_qrels,
            all_valid_docs, expected_dev_qids, cfg_path, run_dir, init_col=init_col,
        )
        table_rows.append({
            "system": label,
            "model": model_name,
            "top_k": 50,
            "cv_ndcg10": f"{res['cv_mean']:.4f}",
            "quant_ndcg10": f"{res['quant_ndcg10']:.4f}",
            "law_ndcg10": f"{res['law_ndcg10']:.4f}",
            "workplace_ndcg10": f"{res['workplace_ndcg10']:.4f}",
            "macro_ndcg10": f"{res['macro_ndcg10']:.4f}",
            "macro_std": f"{res['macro_std']:.4f}",
            "recall_10": f"{res['recall_10']:.4f}",
            "recall_100": f"{res['recall_100']:.4f}",
            "map_10": f"{res['map_10']:.4f}",
            "mrr": f"{res['mrr']:.4f}",
            "latency_ms_per_query": tm_ref["latency_ms_per_query"],
            "total_cpu_seconds": tm_ref["total_cpu_seconds"],
        })

    out_csv = table_dir / "cross_encoder.csv"
    df_out = pd.DataFrame(table_rows)
    df_out.to_csv(out_csv, index=False)
    print("\n" + "=" * 80)
    print(f"Saved {out_csv}:")
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
