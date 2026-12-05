"""
src/a3/run_ablations.py
Prompt 9: Full 5-seed A3 Ablation Suite on Proposed-A3 Full.

Ablations:
  1. Reference: Full Proposed-A3 (5 feature groups, Dense-512 pool, LambdaRank)
  2. Single feature-group removals: -temporal, -dense, -lexical, -cross_encoder, -temporal_parse
  3. 2-way interaction ablations: -(temporal + dense), -(lexical + dense)
  4. Loss change: Pointwise (L2 regression) vs Listwise (LambdaRank)
  5. Candidate pool change (with explicit Gold Pool Recall control):
       BM25-Clean@100, Dense-512@100 (Full), Clean-Union-512
  6. Document length change (with explicit Gold Pool Recall control):
       256 tokens (Dense-256@100), 512 tokens (Full), MaxP (chunked 256w)

Outputs:
  data/processed/a3/maxp_scores_{train,dev}.parquet
  outputs/a3/tables/ablations_a3.csv
  outputs/a3/ablation_notes.md
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
import spacy
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_qrels, load_queries_1a
from src.a2.features_a2 import CorpusTFIDF, extract_features_for_candidates
from src.a2.rerank_a2 import downsample_negatives_per_query, evaluate_predictions_to_run
from src.a3.cross_encoder import clean_text, merge_ce_features
from src.a3.experiment_logger import evaluate_run_a3
from src.a3.first_stage_fusion import add_query_norm_and_z, load_yaml, prepare_lgbm_sorted
from src.a3.temporal_decomposition import (
    YEAR_RE,
    clean_html,
    compute_pair_temporal_features,
    parse_temporal_query,
)

DOMAINS = ["quant", "law", "workplace"]
SEEDS = [42, 43, 44, 45, 46]


def paired_bootstrap_ci(
    a_pq: np.ndarray,
    b_pq: np.ndarray,
    q_order: List[Tuple[str, str]],
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Domain-macro weighted difference and stratified paired bootstrap 95% CI."""
    diffs = np.asarray(a_pq, dtype=np.float64) - np.asarray(b_pq, dtype=np.float64)
    dom_indices: Dict[str, np.ndarray] = {}
    for d in DOMAINS:
        dom_indices[d] = np.array([i for i, (dom, _) in enumerate(q_order) if dom == d], dtype=np.int64)

    obs = float(np.mean([diffs[idx].mean() for idx in dom_indices.values()]))
    rng = np.random.default_rng(seed)
    boot_dom_means = []
    for idx in dom_indices.values():
        sample_idx = rng.integers(0, len(idx), size=(n_boot, len(idx)))
        boot_dom_means.append(diffs[idx][sample_idx].mean(axis=1))
    boot_macro = np.mean(boot_dom_means, axis=0)
    lo, hi = np.percentile(boot_macro, [2.5, 97.5])
    return obs, float(lo), float(hi)


def classify_ablation(delta_vs_full: float, ci_lo: float, ci_hi: float, seed_deltas: List[float]) -> str:
    """
    Operational label from Prompt 9:
      negative     : ablation improves over Full (delta > 0 with CI > 0 or >=4/5 seeds higher & mean >= +0.003)
      consistent   : removing hurts & CI excludes 0 & |delta| >= 0.005 (or replacing improves significantly)
      weak         : |delta| >= 0.003 & >=4/5 seeds share direction, CI crosses 0
      within-noise : otherwise
    """
    n_pos = sum(1 for d in seed_deltas if d > 1e-4)
    n_neg = sum(1 for d in seed_deltas if d < -1e-4)
    ci_excl_zero = (ci_lo > 0 and ci_hi > 0) or (ci_lo < 0 and ci_hi < 0)

    if ci_excl_zero and delta_vs_full > 0.002:
        return "negative"
    if n_pos >= 4 and delta_vs_full >= 0.003:
        return "negative"
    if ci_excl_zero and abs(delta_vs_full) >= 0.005:
        return "consistent"
    if abs(delta_vs_full) >= 0.003 and max(n_pos, n_neg) >= 4:
        return "weak"
    return "within-noise"


def build_maxp_and_d256_pools(
    proc_dir: Path, colab_dir: Path, data_root: Path
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build Dense-256@100 and MaxP@100 candidate pools (train & dev) using precomputed
    A2 chunk/256-token embeddings, caching MaxP candidate scores to
    data/processed/a3/maxp_scores_{train,dev}.parquet.
    """
    tr_maxp_p = proc_dir / "maxp_scores_train.parquet"
    dv_maxp_p = proc_dir / "maxp_scores_dev.parquet"
    tr_d256_p = proc_dir / "d256_pool_train.parquet"
    dv_d256_p = proc_dir / "d256_pool_dev.parquet"

    if all(p.exists() for p in [tr_maxp_p, dv_maxp_p, tr_d256_p, dv_d256_p]):
        return (
            pd.read_parquet(tr_d256_p),
            pd.read_parquet(dv_d256_p),
            pd.read_parquet(tr_maxp_p),
            pd.read_parquet(dv_maxp_p),
        )

    print("Building Dense-256 and MaxP candidate pools + lexical/temporal features...")
    bm25_cands = {
        "train": pd.read_parquet(proc_dir / "candidates_clean512_train.parquet"),
        "dev": pd.read_parquet(proc_dir / "candidates_clean512_dev.parquet"),
    }

    rows_d256 = {"train": [], "dev": []}
    rows_maxp = {"train": [], "dev": []}

    for dom in DOMAINS:
        d_dir = data_root / dom
        doc_ids = [str(x) for x in json.loads((colab_dir / f"doc_ids_{dom}.json").read_text(encoding="utf-8"))]
        d_embs = np.load(colab_dir / f"emb_docs_{dom}_len256.npy").astype(np.float32)
        d_norm = d_embs / (np.linalg.norm(d_embs, axis=1, keepdims=True) + 1e-10)
        c_embs = np.load(colab_dir / f"emb_chunks_{dom}.npy").astype(np.float32)
        c_norm = c_embs / (np.linalg.norm(c_embs, axis=1, keepdims=True) + 1e-10)
        c2d = np.load(colab_dir / f"chunk_to_doc_index_{dom}.npy").astype(np.int64)

        for split in ["train", "dev"]:
            qrels = load_qrels(d_dir, split)
            q_ids = [str(x) for x in json.loads((colab_dir / f"query_ids_{dom}_{split}.json").read_text(encoding="utf-8"))]
            q_embs = np.load(colab_dir / f"emb_q_{dom}_{split}_prefix_len256.npy").astype(np.float32)

            bm_sub = bm25_cands[split]
            bm_sub = bm_sub[(bm_sub["domain"] == dom) & (bm_sub["in_bm25"] == 1)]
            bm_lookup = {}
            for _, r in bm_sub.iterrows():
                bm_lookup[(str(r["query_id"]), str(r["doc_id"]))] = (float(r["bm25_score"]), int(r["bm25_rank"]))

            for qi, qid in enumerate(q_ids):
                if qid not in qrels:
                    continue
                gold = {str(d) for d in qrels[qid]}
                q = q_embs[qi] / (np.linalg.norm(q_embs[qi]) + 1e-10)

                s256 = d_norm @ q
                top256 = np.argpartition(s256, -100)[-100:]
                top256 = top256[np.argsort(s256[top256])[::-1]]

                smax = s256.copy()
                np.maximum.at(smax, c2d, c_norm @ q)
                topmp = np.argpartition(smax, -100)[-100:]
                topmp = topmp[np.argsort(smax[topmp])[::-1]]

                for rank, j in enumerate(top256, start=1):
                    did = doc_ids[j]
                    bm_s, bm_r = bm_lookup.get((qid, did), (0.0, 101))
                    in_b = 1 if (qid, did) in bm_lookup else 0
                    rows_d256[split].append({
                        "domain": dom,
                        "query_id": qid,
                        "doc_id": did,
                        "label": 1 if did in gold else 0,
                        "bm25_score": bm_s,
                        "dense_score": float(s256[j]),
                        "dense_rank": rank,
                        "bm25_rank": bm_r,
                        "in_bm25": in_b,
                        "in_dense": 1,
                        "rank_fusion": (1.0 / (60.0 + bm_r)) + (1.0 / (60.0 + rank)),
                    })

                for rank, j in enumerate(topmp, start=1):
                    did = doc_ids[j]
                    bm_s, bm_r = bm_lookup.get((qid, did), (0.0, 101))
                    in_b = 1 if (qid, did) in bm_lookup else 0
                    rows_maxp[split].append({
                        "domain": dom,
                        "query_id": qid,
                        "doc_id": did,
                        "label": 1 if did in gold else 0,
                        "bm25_score": bm_s,
                        "dense_score": float(smax[j]),
                        "dense_rank": rank,
                        "bm25_rank": bm_r,
                        "in_bm25": in_b,
                        "in_dense": 1,
                        "rank_fusion": (1.0 / (60.0 + bm_r)) + (1.0 / (60.0 + rank)),
                    })

        del d_embs, d_norm, c_embs, c_norm
        gc.collect()

    out_frames = {}
    for key, store in [("d256", rows_d256), ("maxp", rows_maxp)]:
        df_tr = pd.DataFrame(store["train"])
        df_dv = pd.DataFrame(store["dev"])
        dom_c, dom_t, dom_q = {}, {}, {}
        for dom in DOMAINS:
            d_dir = data_root / dom
            doc_ids, doc_texts = load_corpus(d_dir)
            needed = set(df_tr[df_tr["domain"] == dom]["doc_id"]) | set(df_dv[df_dv["domain"] == dom]["doc_id"])
            dom_c[dom] = {d: t for d, t in zip(doc_ids, doc_texts) if d in needed}
            dom_t[dom] = CorpusTFIDF(doc_texts, max_features=15000)
            dom_q[dom] = {q["id"]: q["query"] for q in load_queries_1a(d_dir, "train") + load_queries_1a(d_dir, "dev")}
            del doc_ids, doc_texts
            gc.collect()
        f_tr = add_query_norm_and_z(extract_features_for_candidates(df_tr, dom_c, dom_t, dom_q))
        f_dv = add_query_norm_and_z(extract_features_for_candidates(df_dv, dom_c, dom_t, dom_q))
        out_frames[key] = (f_tr, f_dv)

    out_frames["d256"][0].to_parquet(tr_d256_p, index=False)
    out_frames["d256"][1].to_parquet(dv_d256_p, index=False)
    out_frames["maxp"][0].to_parquet(tr_maxp_p, index=False)
    out_frames["maxp"][1].to_parquet(dv_maxp_p, index=False)
    return out_frames["d256"][0], out_frames["d256"][1], out_frames["maxp"][0], out_frames["maxp"][1]


def ensure_extra_features(
    df: pd.DataFrame,
    split: str,
    proc_dir: Path,
    data_root: Path,
    nlp,
    ce_cache: Dict[str, pd.DataFrame],
    q_map: Dict[str, str],
    d_map: Dict[str, str],
    rank_col: str = "dense_rank",
) -> pd.DataFrame:
    """Ensure temporal_parse + MiniLM CE top-50 features are present on arbitrary pool df."""
    # 1. Temporal parse features
    tp_cols = ["tp_has_constraint", "tp_has_year_bound", "tp_satisfies_bound", "tp_violation_dist", "tp_soft_boost"]
    if not all(c in df.columns for c in tp_cols):
        parsed_q = {qid: parse_temporal_query(qtxt, nlp) for qid, qtxt in q_map.items()}
        doc_yrs = {did: {int(y) for y in YEAR_RE.findall(d_map[did])} for did in d_map}
        tp_df = compute_pair_temporal_features(df, parsed_q, doc_yrs, tolerance=0)
        df = df.merge(tp_df, on=["domain", "query_id", "doc_id"], how="left")
        for c in tp_cols:
            df[c] = df[c].fillna(0.0).astype(np.float32)

    # 2. MiniLM CE features (cache top-50 pairs for rank_col <= 50)
    if "ce_minilm_score" not in df.columns:
        extra_p = proc_dir / "ce_cache" / f"minilm_{split}_pool_extra.parquet"
        cached = ce_cache[split].copy()
        if extra_p.exists():
            ex_df = pd.read_parquet(extra_p)
            cached = pd.concat([cached, ex_df], ignore_index=True).drop_duplicates(subset=["domain", "query_id", "doc_id"])

        need_df = df[df[rank_col] <= 50][["domain", "query_id", "doc_id"]].drop_duplicates()
        have_keys = set(zip(cached["domain"], cached["query_id"].astype(str), cached["doc_id"].astype(str)))
        missing_rows = [
            (dom, str(qid), str(did))
            for dom, qid, did in zip(need_df["domain"], need_df["query_id"], need_df["doc_id"])
            if (dom, str(qid), str(did)) not in have_keys
        ]
        if missing_rows:
            print(f"  [CPU MiniLM CE cache] Scoring {len(missing_rows)} new {split} pairs for ablation pools...")
            model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512, device="cpu")
            pairs = [(q_map[qid], d_map[did]) for _, qid, did in missing_rows]
            scores = np.asarray(model.predict(pairs, batch_size=32, show_progress_bar=False), dtype=np.float32).ravel()
            new_df = pd.DataFrame({
                "domain": [r[0] for r in missing_rows],
                "query_id": [r[1] for r in missing_rows],
                "doc_id": [r[2] for r in missing_rows],
                "ce_score": scores,
            })
            if extra_p.exists():
                prev = pd.read_parquet(extra_p)
                new_df = pd.concat([prev, new_df], ignore_index=True).drop_duplicates(subset=["domain", "query_id", "doc_id"])
            new_df.to_parquet(extra_p, index=False)
            cached = pd.concat([cached, new_df], ignore_index=True).drop_duplicates(subset=["domain", "query_id", "doc_id"])

        df = merge_ce_features(df, cached, "minilm")
    return df


def compute_pool_recall(df: pd.DataFrame, qrels_by_dom: Dict[str, dict]) -> float:
    """Compute unweighted domain-macro gold recall inside candidate pool df."""
    dom_rec = []
    for dom in DOMAINS:
        sub = df[df["domain"] == dom]
        by_q = sub.groupby("query_id")["doc_id"].apply(lambda s: set(s.astype(str))).to_dict()
        q_recs = []
        for qid, gold in qrels_by_dom[dom].items():
            gset = set(gold.keys()) if isinstance(gold, dict) else set(gold)
            if not gset:
                continue
            cand = by_q.get(str(qid), set())
            q_recs.append(len(cand & gset) / len(gset))
        dom_rec.append(float(np.mean(q_recs)) if q_recs else 0.0)
    return float(np.mean(dom_rec))


def eval_ablation_variant(
    name: str,
    group_type: str,
    hypothesis: str,
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    features: List[str],
    best_cfg: dict,
    dev_qrels: Dict[str, dict],
    q_order: List[Tuple[str, str]],
    objective: str = "lambdarank",
    use_init_score: bool = False,
) -> Tuple[dict, np.ndarray, List[float]]:
    """Train across 5 seeds, return summary dict, seed-averaged per-query nDCG@10, and seed macros."""
    dev_sorted = dev_df.sort_values(by=["domain", "query_id", "doc_id"]).reset_index(drop=True)
    X_dev = dev_sorted[features].values.astype(np.float32)
    init_scale = float(best_cfg["init_scale"]) if use_init_score else 0.0
    init_dev = init_scale * dev_sorted["dense_score_z"].values.astype(np.float64) if init_scale > 0 else None

    seed_aggs = []
    seed_macros = []
    seed_pq_vecs = []

    for seed in SEEDS:
        tr_down = downsample_negatives_per_query(train_df, max_negatives=50, seed=seed)
        X_tr, y_tr, g_tr, df_tr_s = prepare_lgbm_sorted(tr_down, features)
        init_tr = init_scale * df_tr_s["dense_score_z"].values.astype(np.float64) if init_scale > 0 else None

        if objective == "lambdarank":
            model = lgb.LGBMRanker(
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
                model.fit(X_tr, y_tr, group=g_tr, init_score=init_tr)
            else:
                model.fit(X_tr, y_tr, group=g_tr)
        else:
            model = lgb.LGBMRegressor(
                objective="regression",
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
            model.fit(X_tr, y_tr.astype(np.float32))

        raw_dev = model.predict(X_dev)
        preds = (init_dev + raw_dev) if init_dev is not None else raw_dev
        run = evaluate_predictions_to_run(dev_sorted, preds, top_k=100)
        pq, agg = evaluate_run_a3(run, dev_qrels)
        seed_aggs.append(agg)
        seed_macros.append(float(agg["macro"]["ndcg_cut_10"]))
        seed_pq_vecs.append(np.array([pq[d][q]["ndcg_cut_10"] for d, q in q_order], dtype=np.float64))

    mean_pq = np.mean(seed_pq_vecs, axis=0)
    summary = {
        "ablation": name,
        "group_type": group_type,
        "hypothesis": hypothesis,
        "pool_recall": compute_pool_recall(dev_df, dev_qrels),
        "quant_ndcg10": float(np.mean([a["per_domain"]["quant"]["ndcg_cut_10"] for a in seed_aggs])),
        "law_ndcg10": float(np.mean([a["per_domain"]["law"]["ndcg_cut_10"] for a in seed_aggs])),
        "workplace_ndcg10": float(np.mean([a["per_domain"]["workplace"]["ndcg_cut_10"] for a in seed_aggs])),
        "macro_ndcg10": float(np.mean(seed_macros)),
        "macro_std": float(np.std(seed_macros)),
        "recall_10": float(np.mean([a["macro"]["recall_10"] for a in seed_aggs])),
        "recall_100": float(np.mean([a["macro"]["recall_100"] for a in seed_aggs])),
        "map_10": float(np.mean([a["macro"]["map_cut_10"] for a in seed_aggs])),
        "mrr": float(np.mean([a["macro"]["recip_rank"] for a in seed_aggs])),
    }
    return summary, mean_pq, seed_macros


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/a3/final_proposed_a3.yaml")
    args = parser.parse_args()

    base_cfg = load_yaml(ROOT / "configs" / "a3" / "base.yaml")
    final_cfg = load_yaml(ROOT / args.config)
    meta = json.loads((ROOT / "outputs" / "a3" / "checkpoints" / "final_proposed_a3_meta.json").read_text(encoding="utf-8"))
    best_cfg = meta["best_cv_config"]

    data_root = ROOT / base_cfg["paths"]["data_root"]
    proc_dir = ROOT / base_cfg["paths"]["processed_dir"]
    colab_dir = ROOT / base_cfg["paths"]["colab_dir"]
    table_dir = ROOT / base_cfg["paths"]["table_dir"]

    dev_qrels = {d: load_qrels(data_root / d, "dev") for d in DOMAINS}
    q_order = [(d, str(q)) for d in DOMAINS for q in sorted(dev_qrels[d].keys())]

    groups = final_cfg["feature_groups"]
    all_features = [f for g in groups.values() for f in g]
    use_init = float(best_cfg.get("init_scale", 0.0)) > 0

    full_tr = pd.read_parquet(proc_dir / "features_proposed_a3_full_train.parquet")
    full_dv = pd.read_parquet(proc_dir / "features_proposed_a3_full_dev.parquet")

    # Build/load union, bm25, d256, maxp pools
    d256_tr, d256_dv, maxp_tr, maxp_dv = build_maxp_and_d256_pools(proc_dir, colab_dir, data_root)
    union_tr = pd.read_parquet(proc_dir / "features_clean512_train.parquet")
    union_dv = pd.read_parquet(proc_dir / "features_clean512_dev.parquet")

    nlp = spacy.load("en_core_web_sm")
    ce_cache = {
        "train": pd.read_parquet(proc_dir / "ce_cache" / "minilm_train_top50.parquet"),
        "dev": pd.read_parquet(proc_dir / "ce_cache" / "minilm_dev_top50.parquet"),
    }

    # Build text lookup for any missing CE pairs across bm25/d256/maxp
    needed_docs = (
        set(union_tr["doc_id"]) | set(union_dv["doc_id"])
        | set(d256_tr["doc_id"]) | set(d256_dv["doc_id"])
        | set(maxp_tr["doc_id"]) | set(maxp_dv["doc_id"])
    )
    q_map, d_map = {}, {}
    for dom in DOMAINS:
        d_dir = data_root / dom
        for q in load_queries_1a(d_dir, "train") + load_queries_1a(d_dir, "dev"):
            q_map[str(q["id"])] = clean_text(q["query"])
        doc_ids, doc_texts = load_corpus(d_dir)
        for did, txt in zip(doc_ids, doc_texts):
            if did in needed_docs:
                d_map[did] = clean_text(txt)

    print("Preparing extra features for alternative pools & length variants...")
    union_tr = ensure_extra_features(union_tr, "train", proc_dir, data_root, nlp, ce_cache, q_map, d_map, rank_col="bm25_rank")
    union_dv = ensure_extra_features(union_dv, "dev", proc_dir, data_root, nlp, ce_cache, q_map, d_map, rank_col="bm25_rank")
    bm25_tr = union_tr[union_tr["in_bm25"] == 1].copy()
    bm25_dv = union_dv[union_dv["in_bm25"] == 1].copy()

    d256_tr = ensure_extra_features(d256_tr, "train", proc_dir, data_root, nlp, ce_cache, q_map, d_map, rank_col="dense_rank")
    d256_dv = ensure_extra_features(d256_dv, "dev", proc_dir, data_root, nlp, ce_cache, q_map, d_map, rank_col="dense_rank")
    maxp_tr = ensure_extra_features(maxp_tr, "train", proc_dir, data_root, nlp, ce_cache, q_map, d_map, rank_col="dense_rank")
    maxp_dv = ensure_extra_features(maxp_dv, "dev", proc_dir, data_root, nlp, ce_cache, q_map, d_map, rank_col="dense_rank")

    variants = [
        ("Full Proposed-A3 (5 groups, Dense-512, Listwise)", "Reference",
         "Reference 5-group LambdaRank model trained on Dense-512@100 pool.",
         full_tr, full_dv, all_features, "lambdarank", use_init),

        ("- temporal (A2 year/recency)", "Single Group Removal",
         "Hypothesis: Raw year overlap/distance features aid chronological matching; removing them hurts temporal queries.",
         full_tr, full_dv, [f for f in all_features if f not in groups["temporal"]], "lambdarank", use_init),

        ("- dense (bge-small scores/ranks)", "Single Group Removal",
         "Hypothesis: Bi-encoder dense similarity provides coarse semantic calibration beyond CE/lexical features.",
         full_tr, full_dv, [f for f in all_features if f not in groups["dense"]], "lambdarank", False),

        ("- lexical (BM25/TFIDF/length)", "Single Group Removal",
         "Hypothesis: Exact lexical overlap stabilizes technical/entity queries (especially quant) against dense drift.",
         full_tr, full_dv, [f for f in all_features if f not in groups["lexical"]], "lambdarank", use_init),

        ("- cross_encoder (MiniLM CE)", "Single Group Removal",
         "Hypothesis: Cross-encoder fine-grained query-doc interaction is the single largest semantic accuracy driver.",
         full_tr, full_dv, [f for f in all_features if f not in groups["cross_encoder"]], "lambdarank", use_init),

        ("- temporal_parse (regex+spaCy bounds)", "Single Group Removal",
         "Hypothesis: Parsed query year constraints help rank docs satisfying temporal intervals when constraints exist.",
         full_tr, full_dv, [f for f in all_features if f not in groups["temporal_parse"]], "lambdarank", use_init),

        ("- (temporal + dense) [2-way]", "2-Way Interaction",
         "Hypothesis: Removing both temporal and dense tests whether their combined drop exceeds additive single-group effects.",
         full_tr, full_dv, [f for f in all_features if f not in (groups["temporal"] + groups["dense"])], "lambdarank", False),

        ("- (lexical + dense) [2-way]", "2-Way Interaction",
         "Hypothesis: Removing both first-stage retrievers leaves only CE + temporal cues, testing cross-encoder self-sufficiency.",
         full_tr, full_dv, [f for f in all_features if f not in (groups["lexical"] + groups["dense"])], "lambdarank", False),

        ("Loss: Pointwise (L2 regression)", "Loss Function",
         "Hypothesis: Listwise LambdaRank directly optimizes NDCG top ranks vs unweighted pointwise MSE over binary labels.",
         full_tr, full_dv, all_features, "regression", False),

        ("Pool: BM25-Clean@100", "Candidate Pool",
         "Hypothesis: BM25-Clean pool limits gold recall vs Dense-512, testing coverage ceiling vs ranking quality.",
         bm25_tr, bm25_dv, all_features, "lambdarank", False),

        ("Pool: Clean-Union-512 (BM25+Dense)", "Candidate Pool",
         "Hypothesis: Union pool increases gold recall ceiling (+0.0925) but injects lexical distractors that may dilute top-10.",
         union_tr, union_dv, all_features, "lambdarank", False),

        ("Doc Length: 256 tokens (Dense-256)", "Document Length",
         "Hypothesis: 256-token truncation misses late-article temporal/factual context needed in law and workplace.",
         d256_tr, d256_dv, all_features, "lambdarank", False),

        ("Doc Length: MaxP (256w chunks)", "Document Length",
         "Hypothesis: Passage-level MaxP recovers late-document evidence while preserving short-chunk precision.",
         maxp_tr, maxp_dv, all_features, "lambdarank", False),
    ]

    v0 = variants[0]
    ref_sum, ref_pq, ref_seeds = eval_ablation_variant(
        v0[0], v0[1], v0[2], v0[3], v0[4], v0[5],
        best_cfg, dev_qrels, q_order, objective=v0[6], use_init_score=v0[7],
    )
    rows = []
    rows.append({
        **{k: ref_sum[k] for k in ["ablation", "group_type", "hypothesis", "pool_recall", "quant_ndcg10", "law_ndcg10",
                                    "workplace_ndcg10", "macro_ndcg10", "macro_std", "recall_10", "recall_100", "map_10", "mrr"]},
        "delta_vs_full": 0.0,
        "ci_low": 0.0,
        "ci_high": 0.0,
        "label": "reference",
    })

    for v in variants[1:]:
        s, pq, s_macs = eval_ablation_variant(
            v[0], v[1], v[2], v[3], v[4], v[5],
            best_cfg, dev_qrels, q_order, objective=v[6], use_init_score=v[7],
        )
        delta, lo, hi = paired_bootstrap_ci(pq, ref_pq, q_order=q_order, n_boot=10000, seed=42)
        s_deltas = [sm - rm for sm, rm in zip(s_macs, ref_seeds)]
        lbl = classify_ablation(delta, lo, hi, s_deltas)
        rows.append({
            **{k: s[k] for k in ["ablation", "group_type", "hypothesis", "pool_recall", "quant_ndcg10", "law_ndcg10",
                                  "workplace_ndcg10", "macro_ndcg10", "macro_std", "recall_10", "recall_100", "map_10", "mrr"]},
            "delta_vs_full": delta,
            "ci_low": lo,
            "ci_high": hi,
            "label": lbl,
        })

    df_out = pd.DataFrame(rows)
    for col in ["pool_recall", "quant_ndcg10", "law_ndcg10", "workplace_ndcg10", "macro_ndcg10", "macro_std",
                "recall_10", "recall_100", "map_10", "mrr", "delta_vs_full", "ci_low", "ci_high"]:
        df_out[col] = df_out[col].map(lambda x: f"{float(x):.4f}" if col not in ("delta_vs_full", "ci_low", "ci_high") else f"{float(x):+.4f}")

    out_csv = table_dir / "ablations_a3.csv"
    df_out.to_csv(out_csv, index=False)

    # Write detailed ablation notes
    by_name = {r["ablation"]: r for r in rows}
    d_temp = float(by_name["- temporal (A2 year/recency)"]["delta_vs_full"])
    d_dense = float(by_name["- dense (bge-small scores/ranks)"]["delta_vs_full"])
    d_lex = float(by_name["- lexical (BM25/TFIDF/length)"]["delta_vs_full"])
    d_td = float(by_name["- (temporal + dense) [2-way]"]["delta_vs_full"])
    d_ld = float(by_name["- (lexical + dense) [2-way]"]["delta_vs_full"])

    notes = [
        "# A3 Ablation Study Notes (`Proposed-A3 Full`, 5 Seeds, 10k Paired Bootstrap CIs)",
        "",
        "## Summary Table",
        "",
        "| Ablation | Pool Recall | Macro nDCG@10 (± std) | $\\Delta$ vs Full | 95% Bootstrap CI | Classification |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        notes.append(
            f"| {r['ablation']} | {r['pool_recall']:.4f} | {r['macro_ndcg10']:.4f} ± {r['macro_std']:.4f} | "
            f"{r['delta_vs_full']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | `{r['label']}` |"
        )

    notes += [
        "",
        "## Key Diagnostic Takeaways",
        "",
        "1. **2-Way Interaction Analysis (`temporal x dense` and `lexical x dense`)**:",
        f"   - Individual drops: `-temporal` = `{d_temp:+.4f}`, `-dense` = `{d_dense:+.4f}`, sum = `{d_temp + d_dense:+.4f}`; actual `-(temporal + dense)` = `{d_td:+.4f}`.",
        f"   - Individual drops: `-lexical` = `{d_lex:+.4f}`, `-dense` = `{d_dense:+.4f}`, sum = `{d_lex + d_dense:+.4f}`; actual `-(lexical + dense)` = `{d_ld:+.4f}`.",
        "2. **Coverage vs. Ranking Separation**:",
        f"   - `BM25-Clean@100` caps gold recall at `{by_name['Pool: BM25-Clean@100']['pool_recall']:.4f}` vs Dense-512 `{ref_sum['pool_recall']:.4f}`.",
        f"   - `Clean-Union-512` raises gold recall ceiling to `{by_name['Pool: Clean-Union-512 (BM25+Dense)']['pool_recall']:.4f}`, isolating ranking difficulty on BM25-only negatives.",
        "3. **Hypothesis Outcomes per Ablation**:",
        "",
    ]
    for r in rows[1:]:
        notes.append(
            f"- **{r['ablation']}** (`{r['label']}`): {r['hypothesis']} "
            f"Observed $\\Delta$ = `{r['delta_vs_full']:+.4f}` (95% CI `[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]`, pool recall `{r['pool_recall']:.4f}`)."
        )

    notes_p = ROOT / "outputs" / "a3" / "ablation_notes.md"
    notes_p.write_text("\n".join(notes) + "\n", encoding="utf-8")
    print(f"Saved {out_csv} and {notes_p}")
    print(df_out[["ablation", "pool_recall", "macro_ndcg10", "delta_vs_full", "ci_low", "ci_high", "label"]].to_string(index=False))


if __name__ == "__main__":
    main()
