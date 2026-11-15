"""
src/a2/run_a6.py
A6 Ablation: Dense sequence length 256 vs 512, MaxP chunked scoring.
Runs A6a (frozen dense 256 vs 512), A6b (full proposed rebuilt with 512-token dense features),
A6c (MaxP chunked scoring), and gold-doc length analysis.

Outputs:
  outputs/a2/tables/a6_results.csv        — per-domain and macro metrics for A6a/A6b/A6c
  outputs/a2/tables/a6_gold_length.csv    — share of long gold docs, nDCG split by gold-long vs gold-short
  outputs/a2/runs/a6_dense256_dev.run     — TREC run (A6a frozen dense 256)
  outputs/a2/runs/a6_dense512_dev.run     — TREC run (A6a frozen dense 512)
  outputs/a2/runs/a6_maxp_dev.run         — TREC run (A6c MaxP)
  outputs/a2/runs/a6b_seed{42..46}.run    — TREC runs (A6b full proposed with 512 dense)
  outputs/a2/tables/ablation_per_query.csv (APPENDED with A6b rows)
  outputs/a2/tables/ablations.csv         (UPDATED: A6 row replaced with real numbers)
  outputs/a2/tables/significance.csv      (APPENDED with A6 paired tests + Holm correction)
"""
import sys
import json
import time
import gc
from pathlib import Path
from typing import Dict, List, Tuple, Any, Set

import numpy as np
import pandas as pd
import lightgbm as lgb
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_queries_1a, load_qrels
from src.a2.eval_utils import (
    evaluate_run_per_query,
    aggregate_scores,
    write_trec_run,
    METRICS,
)
from src.a2.features_a2 import FEATURE_COLUMNS, extract_years
from src.a2.rerank_a2 import (
    prepare_lgbm_data,
    downsample_negatives_per_query,
    evaluate_predictions_to_run,
    evaluate_system_on_dev,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
COLAB_DIR = ROOT / "data" / "processed" / "a2" / "colab"
RAW_DIR = ROOT / "data" / "raw" / "track1_tempo"
RUNS_DIR = ROOT / "outputs" / "a2" / "runs"
TABLES_DIR = ROOT / "outputs" / "a2" / "tables"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

DOMAINS = ["quant", "law", "workplace"]
SEEDS = [42, 43, 44, 45, 46]
HPARAMS = {
    "n_estimators": 50,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 5,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    "max_negatives_per_query": 50,
}
# Dense feature columns (will be replaced with 512-token versions for A6b)
DENSE_FEAT_COLS = ["dense_score", "dense_rank", "dense_score_norm", "in_dense", "rank_fusion"]
# Features that ARE NOT dense (22 columns kept as-is for A6b)
NON_DENSE_FEATS = [f for f in FEATURE_COLUMNS if f not in DENSE_FEAT_COLS]

TOKEN_LIMIT_256 = 256  # whitespace-token proxy for 256 subword tokens


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_colab_doc_ids(domain: str) -> List[str]:
    with open(COLAB_DIR / f"doc_ids_{domain}.json", encoding="utf-8") as f:
        return [str(x) for x in json.load(f)]


def load_colab_query_ids(domain: str, split: str) -> List[str]:
    with open(COLAB_DIR / f"query_ids_{domain}_{split}.json", encoding="utf-8") as f:
        return [str(x) for x in json.load(f)]


def build_dense_run(
    q_embs: np.ndarray,     # (nQ, 384) float32
    d_embs: np.ndarray,     # (N, 384) float32
    query_ids: List[str],
    doc_ids: List[str],
    top_k: int = 100,
) -> Dict[str, List[Tuple[str, float]]]:
    """Brute-force cosine retrieval. Returns {qid: [(doc_id, score), ...]} top_k."""
    run = {}
    # Normalize doc embeddings once
    d_norm = d_embs / (np.linalg.norm(d_embs, axis=1, keepdims=True) + 1e-10)
    for i, qid in enumerate(query_ids):
        q = q_embs[i].astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-10)
        scores = d_norm @ q         # (N,)
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        run[qid] = [(doc_ids[j], float(scores[j])) for j in top_idx]
    return run


def build_maxp_run(
    q_embs: np.ndarray,       # (nQ, 384) float32
    d_embs_256: np.ndarray,   # (N, 384) float32
    chunk_embs: np.ndarray,   # (C, 384) float32
    chunk_to_doc: np.ndarray, # (C,) int
    query_ids: List[str],
    doc_ids: List[str],
    top_k: int = 100,
) -> Dict[str, List[Tuple[str, float]]]:
    """
    MaxP scoring:
    Scores each document as: max over its chunks if it has chunks (also including the
    256-token full-document embedding emb_docs_{domain}_len256.npy as one candidate),
    otherwise the 256-token embedding score.
    """
    N = len(doc_ids)
    docs_with_chunks = len(np.unique(chunk_to_doc))
    docs_no_chunks = N - docs_with_chunks
    print(f"    MaxP {N} docs: {docs_with_chunks} with chunks, {docs_no_chunks} without chunks (fallback to 256-token score)")

    d_norm = d_embs_256 / (np.linalg.norm(d_embs_256, axis=1, keepdims=True) + 1e-10)
    chunk_embs_norm = chunk_embs / (np.linalg.norm(chunk_embs, axis=1, keepdims=True) + 1e-10)
    run = {}
    for i, qid in enumerate(query_ids):
        q = q_embs[i].astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-10)
        # Base dense256 cosine scores for all documents
        doc_scores = d_norm @ q  # (N,)
        chunk_scores = chunk_embs_norm @ q  # (C,)
        # Scatter-max: for documents with chunks, take max between 256-doc score and chunk scores
        np.maximum.at(doc_scores, chunk_to_doc, chunk_scores)
        top_idx = np.argpartition(doc_scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(doc_scores[top_idx])[::-1]]
        run[qid] = [(doc_ids[j], float(doc_scores[j])) for j in top_idx]
    return run


def eval_dense_run_all_domains(
    domain_runs: Dict[str, Dict[str, List[Tuple[str, float]]]],
    dev_qrels_by_domain: Dict[str, Dict],
    metric: str = "ndcg_cut_10",
) -> Tuple[Dict[str, float], float]:
    """Returns per-domain mean metric and unweighted domain-macro mean."""
    per_domain = {}
    for domain, run in domain_runs.items():
        qrels = dev_qrels_by_domain[domain]
        per_q = evaluate_run_per_query(run, qrels)
        vals = [per_q[qid][metric] for qid in per_q]
        mean_val = float(np.mean(vals)) if vals else 0.0
        per_domain[domain] = mean_val
    macro = float(np.mean(list(per_domain.values()))) if per_domain else 0.0
    return per_domain, macro


def eval_recall_all_domains(
    domain_runs: Dict[str, Dict],
    dev_qrels_by_domain: Dict,
    top_k: int = 100,
) -> Tuple[Dict[str, float], float]:
    """Recall@top_k per domain and unweighted domain-macro mean."""
    per_domain = {}
    for domain, run in domain_runs.items():
        qrels = dev_qrels_by_domain[domain]
        recalls = []
        for qid, gold in qrels.items():
            retrieved = {d for d, _ in run.get(qid, [])[:top_k]}
            gold_set = set(gold) if isinstance(gold, (set, list)) else set(gold.keys())
            recalls.append(len(retrieved & gold_set) / max(len(gold_set), 1))
        per_domain[domain] = float(np.mean(recalls)) if recalls else 0.0
    macro = float(np.mean(list(per_domain.values()))) if per_domain else 0.0
    return per_domain, macro


def run_per_query_dict(
    domain_runs: Dict[str, Dict],
    dev_qrels_by_domain: Dict,
) -> Dict[str, Dict[str, float]]:
    """Flat {qid: {metric: val}} for significance tests."""
    all_pq = {}
    for domain, run in domain_runs.items():
        pq = evaluate_run_per_query(run, dev_qrels_by_domain[domain])
        all_pq.update(pq)
    return all_pq


# ── Bootstrap / permutation helpers ──────────────────────────────────────────

def bootstrap_ci(scores: np.ndarray, n_boot: int = 10000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(scores, len(scores), replace=True).mean() for _ in range(n_boot)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_perm_test(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    obs_diff = np.mean(a - b)
    diffs = a - b
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1, 1], len(diffs), replace=True)
        if abs(np.mean(signs * diffs)) >= abs(obs_diff):
            count += 1
    return count / n_perm


def holm_correction(p_values: List[float]) -> List[float]:
    n = len(p_values)
    order = sorted(range(n), key=lambda i: p_values[i])
    corrected = [0.0] * n
    running_max = 0.0
    for rank, idx in enumerate(order):
        corrected_p = p_values[idx] * (n - rank)
        running_max = max(running_max, corrected_p)
        corrected[idx] = min(running_max, 1.0)
    return corrected


# ── Build 512-token candidate pools and feature df for A6b ───────────────────

def build_a6b_dataframes(
    split: str,
    dev_qrels_by_domain: Dict,
) -> pd.DataFrame:
    """
    Build feature DataFrame for A6b: union pool BM25@100 + Dense512@100,
    with 512-token dense features replacing the standard dense features.
    All other 22 features carried from the existing features_{split}.parquet.
    """
    from src.a2.candidates import read_trec_run_with_scores  # re-use helper

    base_df = pd.read_parquet(ROOT / f"data/processed/a2/features_{split}.parquet")
    # We will rebuild dense features using 512-token embeddings
    # and re-derive the union pool.

    rows_all = []

    for domain in DOMAINS:
        d_dir = RAW_DIR / domain
        qrels = load_qrels(d_dir, split)

        # Load colab doc ids and 512-token doc embeddings
        doc_ids = load_colab_doc_ids(domain)
        doc_id_to_idx = {d: i for i, d in enumerate(doc_ids)}
        emb_docs512 = np.load(COLAB_DIR / f"emb_docs_{domain}_len512.npy").astype(np.float32)
        emb_docs512_norm = emb_docs512 / (np.linalg.norm(emb_docs512, axis=1, keepdims=True) + 1e-10)

        # Load query ids and 512-token query embeddings
        query_ids_ordered = load_colab_query_ids(domain, split)
        emb_q512 = np.load(COLAB_DIR / f"emb_q_{domain}_{split}_prefix_len512.npy").astype(np.float32)
        q_id_to_emb512 = {qid: emb_q512[i] for i, qid in enumerate(query_ids_ordered)}

        # Load BM25 run (from outputs/runs/) for union pool
        bm25_path = ROOT / "outputs" / "runs" / f"bm25_official_{domain}_{split}.trec"
        bm25_run = read_trec_run_with_scores(bm25_path)  # {qid: [(docid, score, rank), ...]}

        # Build dense512 retrieval for each query (top-100)
        dense512_run = {}
        for i, qid in enumerate(query_ids_ordered):
            if split == "dev" and qid not in qrels:
                continue
            if split == "train" and qid not in {str(q) for q in qrels}:
                pass  # include all train queries
            q_emb = emb_q512[i] / (np.linalg.norm(emb_q512[i]) + 1e-10)
            scores = emb_docs512_norm @ q_emb
            top_idx = np.argpartition(scores, -100)[-100:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
            dense512_run[qid] = [(doc_ids[j], float(scores[j]), k+1)
                                 for k, j in enumerate(top_idx)]

        # Get base features (non-dense) for this domain/split
        dom_base = base_df[base_df["domain"] == domain].copy()
        base_lookup = {}
        for _, row in dom_base.iterrows():
            base_lookup[(str(row["query_id"]), str(row["doc_id"]))] = row

        # Build union of BM25 + Dense512 candidate rows
        for qid in sorted(qrels.keys()):
            qid_s = str(qid)
            b_items = {d: (s, r) for d, s, r in bm25_run.get(qid_s, [])}
            d_items = {d: (s, r) for d, s, r in dense512_run.get(qid_s, [])}

            union_docs = set(b_items.keys()) | set(d_items.keys())
            gold_set = qrels[qid] if isinstance(qrels[qid], set) else set(qrels[qid].keys())

            # Min scores for fill values
            min_b = min([s for s, _ in b_items.values()]) if b_items else 0.0
            min_d = min([s for s, _ in d_items.values()]) if d_items else -1.0

            # Compute dense512 score normalization within query pool
            d_scores_pool = np.array([d_items[d][0] if d in d_items else min_d
                                      for d in union_docs], dtype=np.float32)
            min_ds, max_ds = float(d_scores_pool.min()), float(d_scores_pool.max())
            denom_ds = (max_ds - min_ds) if (max_ds - min_ds) > 1e-6 else 1.0

            for doc_id in union_docs:
                in_b = 1 if doc_id in b_items else 0
                in_d = 1 if doc_id in d_items else 0
                b_score = b_items[doc_id][0] if in_b else min_b
                b_rank = b_items[doc_id][1] if in_b else 101
                d_score = d_items[doc_id][0] if in_d else min_d
                d_rank = d_items[doc_id][1] if in_d else 101

                dense_norm = (d_score - min_ds) / denom_ds
                rank_fusion = (1.0 / (60 + b_rank)) + (1.0 / (60 + d_rank))

                # Look up non-dense features from existing feature df
                base_key = (qid_s, str(doc_id))
                if base_key in base_lookup:
                    base_row = base_lookup[base_key]
                    non_dense_vals = {f: float(base_row[f]) for f in NON_DENSE_FEATS}
                else:
                    # Doc not in original pool — set non-dense features to neutral/zero
                    non_dense_vals = {f: 0.0 for f in NON_DENSE_FEATS}
                    # Reasonable defaults for some features
                    non_dense_vals["bm25_rank"] = float(b_rank)
                    non_dense_vals["in_bm25"] = float(in_b)

                label = 1 if str(doc_id) in {str(g) for g in gold_set} else 0

                row_out = {
                    "domain": domain,
                    "query_id": qid_s,
                    "doc_id": str(doc_id),
                    "label": label,
                    **non_dense_vals,
                    "dense_score": d_score,
                    "dense_rank": float(d_rank),
                    "dense_score_norm": dense_norm,
                    "in_dense": float(in_d),
                    "rank_fusion": rank_fusion,
                }
                rows_all.append(row_out)

        del emb_docs512, emb_docs512_norm, emb_q512, q_id_to_emb512
        gc.collect()

    df = pd.DataFrame(rows_all)
    # Ensure feature column ordering matches FEATURE_COLUMNS
    for fc in FEATURE_COLUMNS:
        if fc not in df.columns:
            df[fc] = 0.0
    return df


# ── Gold document length analysis ────────────────────────────────────────────

def gold_length_analysis(
    dev_qrels_by_domain: Dict,
    full_proposed_per_query: Dict[str, float],
) -> pd.DataFrame:
    """
    For each domain: load corpus, compute bge-small subword token length of gold docs using AutoTokenizer.
    Classify queries as 'gold-long' (ANY gold doc > 256 tokens) vs 'gold-short'.
    Report nDCG@10 by group.
    """
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)

    rows = []
    for domain in DOMAINS:
        corpus_ids, corpus_texts = load_corpus(RAW_DIR / domain)
        id2text = {str(d): t for d, t in zip(corpus_ids, corpus_texts)}
        del corpus_texts, corpus_ids
        gc.collect()

        qrels = dev_qrels_by_domain[domain]

        # Tokenize only gold documents for efficiency
        gold_ids = set()
        for qid, gold in qrels.items():
            gold_set = set(gold) if isinstance(gold, (set, list)) else set(gold.keys())
            gold_ids.update(str(g) for g in gold_set)

        doc_tok_len_map = {
            gid: len(tok.encode(id2text[gid], add_special_tokens=False))
            for gid in gold_ids if gid in id2text
        }
        del id2text
        gc.collect()

        n_gold_docs_total = len(gold_ids)
        n_gold_long = sum(1 for gid in gold_ids if doc_tok_len_map.get(gid, 0) > TOKEN_LIMIT_256)
        queries_long = []
        queries_short = []

        for qid, gold in qrels.items():
            gold_set = set(gold) if isinstance(gold, (set, list)) else set(gold.keys())
            is_long = any(doc_tok_len_map.get(str(g), 0) > TOKEN_LIMIT_256 for g in gold_set)
            qid_s = str(qid)
            if is_long:
                queries_long.append(qid_s)
            else:
                queries_short.append(qid_s)

        share_long = n_gold_long / max(n_gold_docs_total, 1)

        ndcg_long = [full_proposed_per_query.get(q, 0.0) for q in queries_long]
        ndcg_short = [full_proposed_per_query.get(q, 0.0) for q in queries_short]

        rows.append({
            "domain": domain,
            "n_gold_docs": n_gold_docs_total,
            "n_gold_long_256": n_gold_long,
            "share_gold_long_256": round(share_long, 4),
            "n_queries_gold_long": len(queries_long),
            "n_queries_gold_short": len(queries_short),
            "ndcg10_gold_long_queries": round(float(np.mean(ndcg_long)) if ndcg_long else 0.0, 5),
            "ndcg10_gold_short_queries": round(float(np.mean(ndcg_short)) if ndcg_short else 0.0, 5),
        })

    # Macro across domains
    all_long = sum(r["n_queries_gold_long"] for r in rows)
    all_short = sum(r["n_queries_gold_short"] for r in rows)
    all_ndcg_long_sum = sum(r["ndcg10_gold_long_queries"] * r["n_queries_gold_long"] for r in rows)
    all_ndcg_short_sum = sum(r["ndcg10_gold_short_queries"] * r["n_queries_gold_short"] for r in rows)
    all_gold = sum(r["n_gold_docs"] for r in rows)
    all_gold_long = sum(r["n_gold_long_256"] for r in rows)
    rows.append({
        "domain": "MACRO",
        "n_gold_docs": all_gold,
        "n_gold_long_256": all_gold_long,
        "share_gold_long_256": round(all_gold_long / max(all_gold, 1), 4),
        "n_queries_gold_long": all_long,
        "n_queries_gold_short": all_short,
        "ndcg10_gold_long_queries": round(all_ndcg_long_sum / max(all_long, 1), 5),
        "ndcg10_gold_short_queries": round(all_ndcg_short_sum / max(all_short, 1), 5),
    })
    return pd.DataFrame(rows)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    t_total = time.time()
    print("=" * 80)
    print("A6 ABLATION: Dense Sequence Length 256 vs 512 + MaxP Chunking")
    print("=" * 80)

    # ── Load dev qrels ────────────────────────────────────────────────────────
    dev_qrels_by_domain = {}
    for domain in DOMAINS:
        dev_qrels_by_domain[domain] = load_qrels(RAW_DIR / domain, "dev")

    all_dev_qids = []
    for domain in DOMAINS:
        for qid in dev_qrels_by_domain[domain]:
            all_dev_qids.append(str(qid))

    # ── A6a: Frozen Dense 256 vs 512 ─────────────────────────────────────────
    print("\n--- A6a: Frozen Dense 256 vs 512 (dev nDCG@10, Recall@100) ---")
    t_a6a = time.time()

    runs_256 = {}
    runs_512 = {}

    for domain in DOMAINS:
        doc_ids = load_colab_doc_ids(domain)
        query_ids_dev = load_colab_query_ids(domain, "dev")

        emb_d256 = np.load(COLAB_DIR / f"emb_docs_{domain}_len256.npy").astype(np.float32)
        emb_d512 = np.load(COLAB_DIR / f"emb_docs_{domain}_len512.npy").astype(np.float32)
        emb_q256 = np.load(COLAB_DIR / f"emb_q_{domain}_dev_prefix_len256.npy").astype(np.float32)
        emb_q512 = np.load(COLAB_DIR / f"emb_q_{domain}_dev_prefix_len512.npy").astype(np.float32)

        runs_256[domain] = build_dense_run(emb_q256, emb_d256, query_ids_dev, doc_ids)
        runs_512[domain] = build_dense_run(emb_q512, emb_d512, query_ids_dev, doc_ids)

        del emb_d256, emb_d512, emb_q256, emb_q512
        gc.collect()

    # Evaluate A6a
    ndcg_256_dom, ndcg_256_mac = eval_dense_run_all_domains(runs_256, dev_qrels_by_domain)
    ndcg_512_dom, ndcg_512_mac = eval_dense_run_all_domains(runs_512, dev_qrels_by_domain)
    rec_256_dom, rec_256_mac = eval_recall_all_domains(runs_256, dev_qrels_by_domain)
    rec_512_dom, rec_512_mac = eval_recall_all_domains(runs_512, dev_qrels_by_domain)

    pq_256 = run_per_query_dict(runs_256, dev_qrels_by_domain)
    pq_512 = run_per_query_dict(runs_512, dev_qrels_by_domain)

    print(f"  Dense256 Macro nDCG@10 = {ndcg_256_mac:.5f} | Recall@100 = {rec_256_mac:.5f}")
    print(f"  Dense512 Macro nDCG@10 = {ndcg_512_mac:.5f} | Recall@100 = {rec_512_mac:.5f}")
    print(f"  Delta (512-256) = {ndcg_512_mac - ndcg_256_mac:+.5f}")
    print(f"  A6a done in {time.time()-t_a6a:.1f}s")

    # Save A6a TREC runs
    write_trec_run(
        str(RUNS_DIR / "a6_dense256_dev.run"),
        {qid: items for domain_run in runs_256.values() for qid, items in domain_run.items()},
        run_id="a6_dense256",
    )
    write_trec_run(
        str(RUNS_DIR / "a6_dense512_dev.run"),
        {qid: items for domain_run in runs_512.values() for qid, items in domain_run.items()},
        run_id="a6_dense512",
    )

    # ── A6c: MaxP Chunked Scoring ─────────────────────────────────────────────
    print("\n--- A6c: MaxP Chunked Scoring (dev nDCG@10, Recall@100) ---")
    t_a6c = time.time()

    runs_maxp = {}
    for domain in DOMAINS:
        doc_ids = load_colab_doc_ids(domain)
        query_ids_dev = load_colab_query_ids(domain, "dev")

        emb_q256 = np.load(COLAB_DIR / f"emb_q_{domain}_dev_prefix_len256.npy").astype(np.float32)
        emb_d256 = np.load(COLAB_DIR / f"emb_docs_{domain}_len256.npy").astype(np.float32)
        chunk_embs = np.load(COLAB_DIR / f"emb_chunks_{domain}.npy").astype(np.float32)
        chunk_to_doc = np.load(COLAB_DIR / f"chunk_to_doc_index_{domain}.npy").astype(np.int64)

        runs_maxp[domain] = build_maxp_run(emb_q256, emb_d256, chunk_embs, chunk_to_doc,
                                           query_ids_dev, doc_ids)
        del emb_q256, emb_d256, chunk_embs, chunk_to_doc
        gc.collect()

    ndcg_maxp_dom, ndcg_maxp_mac = eval_dense_run_all_domains(runs_maxp, dev_qrels_by_domain)
    rec_maxp_dom, rec_maxp_mac = eval_recall_all_domains(runs_maxp, dev_qrels_by_domain)
    pq_maxp = run_per_query_dict(runs_maxp, dev_qrels_by_domain)

    print(f"  MaxP Macro nDCG@10 = {ndcg_maxp_mac:.5f} | Recall@100 = {rec_maxp_mac:.5f}")
    print(f"  Delta MaxP vs Dense256 = {ndcg_maxp_mac - ndcg_256_mac:+.5f}")
    print(f"  A6c done in {time.time()-t_a6c:.1f}s")

    write_trec_run(
        str(RUNS_DIR / "a6_maxp_dev.run"),
        {qid: items for domain_run in runs_maxp.values() for qid, items in domain_run.items()},
        run_id="a6_maxp",
    )

    # ── A7: Dense Retrieval Without Query Prefix ─────────────────────────────
    print("\n--- A7: Dense Retrieval Without Query Prefix ---")
    t_a7 = time.time()
    runs_a7 = {}
    for domain in DOMAINS:
        doc_ids = load_colab_doc_ids(domain)
        query_ids_dev = load_colab_query_ids(domain, "dev")
        emb_d256 = np.load(COLAB_DIR / f"emb_docs_{domain}_len256.npy").astype(np.float32)
        emb_q_noprefix = np.load(COLAB_DIR / f"emb_q_{domain}_dev_noprefix_len256.npy").astype(np.float32)
        runs_a7[domain] = build_dense_run(emb_q_noprefix, emb_d256, query_ids_dev, doc_ids)
        del emb_d256, emb_q_noprefix
        gc.collect()

    ndcg_a7_dom, ndcg_a7_mac = eval_dense_run_all_domains(runs_a7, dev_qrels_by_domain)
    rec_a7_dom, rec_a7_mac = eval_recall_all_domains(runs_a7, dev_qrels_by_domain)
    pq_a7 = run_per_query_dict(runs_a7, dev_qrels_by_domain)
    print(f"  A7 Without Prefix Macro nDCG@10 = {ndcg_a7_mac:.5f} (Δ={ndcg_a7_mac - ndcg_256_mac:+.5f} vs Dense256)")
    print(f"  A7 done in {time.time()-t_a7:.1f}s")

    # ── A6b: Full Proposed rebuilt with 512-token Dense Features ─────────────
    print("\n--- A6b: Full Proposed with 512-token dense (5 seeds) ---")
    t_a6b = time.time()

    print("  Building A6b train DataFrame with 512-token dense features...")
    train_df_512 = build_a6b_dataframes("train", dev_qrels_by_domain)
    print(f"  A6b train DF shape: {train_df_512.shape}")

    print("  Building A6b dev DataFrame with 512-token dense features...")
    dev_df_512 = build_a6b_dataframes("dev", dev_qrels_by_domain)
    print(f"  A6b dev DF shape: {dev_df_512.shape}")

    # Verify feature columns all present
    for fc in FEATURE_COLUMNS:
        assert fc in train_df_512.columns, f"Missing feature {fc} in A6b train df"
        assert fc in dev_df_512.columns, f"Missing feature {fc} in A6b dev df"

    seed_aggs_a6b = []
    per_query_rows_a6b = []

    for seed in SEEDS:
        p_train_down = downsample_negatives_per_query(
            train_df_512,
            max_negatives=HPARAMS["max_negatives_per_query"],
            seed=seed,
        )
        X_tr, y_tr, g_tr, _ = prepare_lgbm_data(p_train_down, FEATURE_COLUMNS, is_ranker=True)
        model = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=HPARAMS["n_estimators"],
            num_leaves=HPARAMS["num_leaves"],
            learning_rate=HPARAMS["learning_rate"],
            min_child_samples=HPARAMS["min_child_samples"],
            subsample=HPARAMS["bagging_fraction"],
            subsample_freq=HPARAMS["bagging_freq"],
            colsample_bytree=HPARAMS["feature_fraction"],
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        model.fit(X_tr, y_tr, group=g_tr)
        dev_preds = model.predict(dev_df_512[FEATURE_COLUMNS].values.astype(np.float32))
        dev_run = evaluate_predictions_to_run(dev_df_512, dev_preds, top_k=100)

        # Save TREC run
        write_trec_run(str(RUNS_DIR / f"a6b_seed{seed}.run"), dev_run, run_id=f"a6b_s{seed}")

        domain_per_q, agg = evaluate_system_on_dev(dev_run, dev_qrels_by_domain)
        seed_aggs_a6b.append(agg)

        for d, q_dict in domain_per_q.items():
            for qid, m_dict in q_dict.items():
                per_query_rows_a6b.append({
                    "ablation": "A6b Proposed 512-token",
                    "seed": seed,
                    "domain": d,
                    "query_id": qid,
                    "ndcg10": m_dict["ndcg_cut_10"],
                    "recall10": m_dict["recall_10"],
                    "map10": m_dict["map_cut_10"],
                    "mrr": m_dict["recip_rank"],
                })

        macro_v = agg["macro"]["ndcg_cut_10"]
        print(f"  Seed {seed}: Macro nDCG@10 = {macro_v:.5f}")

    a6b_macro_vals = [a["macro"]["ndcg_cut_10"] for a in seed_aggs_a6b]
    a6b_macro_mean = float(np.mean(a6b_macro_vals))
    a6b_macro_std = float(np.std(a6b_macro_vals))
    print(f"  A6b Macro nDCG@10 = {a6b_macro_mean:.5f} ± {a6b_macro_std:.5f}")
    print(f"  A6b done in {time.time()-t_a6b:.1f}s")

    # Per-query A6b (averaged over seeds) for significance testing
    pq_a6b_df = pd.DataFrame(per_query_rows_a6b)
    pq_a6b_mean = pq_a6b_df.groupby("query_id")["ndcg10"].mean().to_dict()

    # ── Gold doc length analysis ──────────────────────────────────────────────
    print("\n--- Gold Document Length Analysis (AutoTokenizer) ---")
    abl_pq_path = TABLES_DIR / "ablation_per_query.csv"
    abl_pq = pd.read_csv(abl_pq_path)
    full_pq_mean = (
        abl_pq[abl_pq["ablation"] == "Full Proposed"]
        .groupby("query_id")["ndcg10"]
        .mean()
        .to_dict()
    )
    full_pq_mean = {str(k): v for k, v in full_pq_mean.items()}

    gold_len_df = gold_length_analysis(dev_qrels_by_domain, full_pq_mean)
    gold_len_path = TABLES_DIR / "a6_gold_length.csv"
    gold_len_df.to_csv(gold_len_path, index=False)
    print(gold_len_df.to_string(index=False))
    print(f"  Saved gold length analysis to {gold_len_path}")

    # ── Significance tests for A6 and A7 ──────────────────────────────────────
    print("\n--- Significance Tests (A6 & A7 with Holm Multiplicity Control) ---")

    # Read existing significance CSV and filter to primary 10 comparisons
    sig_path = TABLES_DIR / "significance.csv"
    existing_sig = pd.read_csv(sig_path)
    existing_sig = existing_sig[
        ~existing_sig["comparison"].str.startswith("A6") &
        ~existing_sig["comparison"].str.startswith("A7")
    ].copy()
    existing_p_raw = existing_sig["p_value_raw"].tolist()
    existing_n = len(existing_p_raw)

    all_qids = all_dev_qids  # list of all dev qids across domains

    def pq_to_array(pq_dict, qids, metric="ndcg_cut_10"):
        return np.array([pq_dict.get(q, {metric: 0.0}).get(metric, 0.0)
                         if isinstance(pq_dict.get(q), dict)
                         else float(pq_dict.get(q, 0.0))
                         for q in qids], dtype=np.float64)

    def pq_mean_to_array(pq_mean_dict, qids):
        return np.array([pq_mean_dict.get(str(q), 0.0) for q in qids], dtype=np.float64)

    arr_256 = pq_to_array(pq_256, all_qids)
    arr_512 = pq_to_array(pq_512, all_qids)
    arr_maxp = pq_to_array(pq_maxp, all_qids)
    arr_a6b = pq_mean_to_array(pq_a6b_mean, all_qids)
    arr_a7 = pq_to_array(pq_a7, all_qids)
    full_pq_all = pq_mean_to_array(full_pq_mean, all_qids)

    nq = len(all_qids)
    new_comparisons = []

    def make_sig_row(name_A, name_B, arr_A, arr_B, std_A=0.0, std_B=0.0):
        mean_A = float(np.mean(arr_A))
        mean_B = float(np.mean(arr_B))
        diff = mean_A - mean_B
        ci_lo, ci_hi = bootstrap_ci(arr_A - arr_B, n_boot=10000, seed=42)
        pval = paired_perm_test(arr_A, arr_B, n_perm=10000, seed=42)
        wins_A = int(np.sum(arr_A > arr_B))
        ties = int(np.sum(arr_A == arr_B))
        losses_A = int(np.sum(arr_A < arr_B))
        return {
            "comparison": name_A + " vs " + name_B,
            "system_A": name_A,
            "system_B": name_B,
            "mean_A": mean_A,
            "mean_B": mean_B,
            "seed_std_A": std_A,
            "seed_std_B": std_B,
            "mean_diff": diff,
            "ci95_low": ci_lo,
            "ci95_high": ci_hi,
            "p_value_raw": pval,
            "wins_A": wins_A,
            "ties": ties,
            "losses_A": losses_A,
            "n_queries": nq,
        }

    new_comparisons.append(make_sig_row(
        "A6a Dense512", "A6a Dense256",
        arr_512, arr_256, std_A=0.0, std_B=0.0,
    ))
    new_comparisons.append(make_sig_row(
        "A6b Proposed512", "Full Proposed (256)",
        arr_a6b, full_pq_all, std_A=a6b_macro_std, std_B=0.019509060012674235,
    ))
    new_comparisons.append(make_sig_row(
        "A6c MaxP", "A6a Dense256",
        arr_maxp, arr_256, std_A=0.0, std_B=0.0,
    ))
    new_comparisons.append(make_sig_row(
        "A7 Without Query Prefix", "A6a Dense256",
        arr_a7, arr_256, std_A=0.0, std_B=0.0,
    ))

    # Apply Holm correction over ALL comparisons (existing 10 + new 4 = 14)
    all_p_raw = existing_p_raw + [r["p_value_raw"] for r in new_comparisons]
    all_p_corr = holm_correction(all_p_raw)

    # Update existing rows with new Holm-corrected p-values
    for i, idx_val in enumerate(existing_sig.index):
        existing_sig.at[idx_val, "p_value_holm"] = all_p_corr[i]
        existing_sig.at[idx_val, "significant_05"] = all_p_corr[i] < 0.05

    # Append new rows
    new_sig_rows = []
    for j, comp in enumerate(new_comparisons):
        idx = existing_n + j
        comp["p_value_holm"] = all_p_corr[idx]
        comp["significant_05"] = all_p_corr[idx] < 0.05
        new_sig_rows.append(comp)

    new_sig_df = pd.DataFrame(new_sig_rows)
    final_sig = pd.concat([existing_sig, new_sig_df], ignore_index=True)
    final_sig.to_csv(sig_path, index=False)
    print(f"  Updated significance.csv ({len(final_sig)} rows total)")
    for r in new_sig_rows:
        print(f"  {r['comparison']}: diff={r['mean_diff']:+.5f} CI=[{r['ci95_low']:.5f},{r['ci95_high']:.5f}] p={r['p_value_raw']:.4f} holm={r['p_value_holm']:.4f}")

    # Update stats_notes.md with all 14 tests
    notes_path = ROOT / "outputs" / "a2" / "stats_notes.md"
    from src.a2.stats import write_stats_notes
    write_stats_notes(notes_path, final_sig, {}, {})
    print(f"  Updated {notes_path}")

    # ── Update ablations.csv ──────────────────────────────────────────────────
    print("\n--- Updating ablations.csv ---")
    ablations_path = TABLES_DIR / "ablations.csv"
    abl_df = pd.read_csv(ablations_path)

    # Drop existing A6 and A7 rows
    abl_df = abl_df[
        ~abl_df["Ablation"].str.startswith("A6") &
        ~abl_df["Ablation"].str.startswith("A7")
    ].copy()

    # Add reference column if missing
    if "reference" not in abl_df.columns:
        abl_df["reference"] = "Full Proposed"

    a6b_domain_means = {}
    for domain in DOMAINS:
        d_vals = [a["per_domain"][domain]["ndcg_cut_10"] for a in seed_aggs_a6b]
        a6b_domain_means[domain] = float(np.mean(d_vals))

    ref_macro = float(abl_df[abl_df["Ablation"] == "Full Proposed"]["macro_ndcg10_mean"].iloc[0])

    new_rows = [
        {
            "Ablation": "A6a Dense 512 (Frozen)",
            "Hypothesis": "Long documents lose temporal context when truncated to 256.",
            "macro_ndcg10_mean": f"{ndcg_512_mac:.5f}",
            "macro_ndcg10_std": "0.00000",
            "delta_vs_full": f"{ndcg_512_mac - ndcg_256_mac:+.5f}",
            "reference": "Dense256",
            "quant_ndcg10": f"{ndcg_512_dom['quant']:.5f}",
            "law_ndcg10": f"{ndcg_512_dom['law']:.5f}",
            "workplace_ndcg10": f"{ndcg_512_dom['workplace']:.5f}",
        },
        {
            "Ablation": "A6b Proposed 512-token",
            "Hypothesis": "512-token encoding improves ranking over 256-token truncation.",
            "macro_ndcg10_mean": f"{a6b_macro_mean:.5f}",
            "macro_ndcg10_std": f"{a6b_macro_std:.5f}",
            "delta_vs_full": f"{a6b_macro_mean - ref_macro:+.5f}",
            "reference": "Full Proposed",
            "quant_ndcg10": f"{a6b_domain_means['quant']:.5f}",
            "law_ndcg10": f"{a6b_domain_means['law']:.5f}",
            "workplace_ndcg10": f"{a6b_domain_means['workplace']:.5f}",
        },
        {
            "Ablation": "A6c MaxP Chunking",
            "Hypothesis": "MaxP over 256-token chunks recovers long-doc signal.",
            "macro_ndcg10_mean": f"{ndcg_maxp_mac:.5f}",
            "macro_ndcg10_std": "0.00000",
            "delta_vs_full": f"{ndcg_maxp_mac - ndcg_256_mac:+.5f}",
            "reference": "Dense256",
            "quant_ndcg10": f"{ndcg_maxp_dom['quant']:.5f}",
            "law_ndcg10": f"{ndcg_maxp_dom['law']:.5f}",
            "workplace_ndcg10": f"{ndcg_maxp_dom['workplace']:.5f}",
        },
        {
            "Ablation": "A7 Without Query Prefix (Dense)",
            "Hypothesis": "Prefix helps asymmetric retrieval.",
            "macro_ndcg10_mean": f"{ndcg_a7_mac:.5f}",
            "macro_ndcg10_std": "0.00000",
            "delta_vs_full": f"{ndcg_a7_mac - ndcg_256_mac:+.5f}",
            "reference": "Dense256",
            "quant_ndcg10": f"{ndcg_a7_dom['quant']:.5f}",
            "law_ndcg10": f"{ndcg_a7_dom['law']:.5f}",
            "workplace_ndcg10": f"{ndcg_a7_dom['workplace']:.5f}",
        },
    ]

    abl_df = pd.concat([abl_df, pd.DataFrame(new_rows)], ignore_index=True)
    # Order columns properly
    col_order = ["Ablation", "Hypothesis", "macro_ndcg10_mean", "macro_ndcg10_std", "delta_vs_full", "reference", "quant_ndcg10", "law_ndcg10", "workplace_ndcg10"]
    abl_df = abl_df[col_order]
    abl_df.to_csv(ablations_path, index=False)
    print(f"  Updated ablations.csv ({len(abl_df)} rows)")
    print(abl_df[["Ablation", "reference", "macro_ndcg10_mean", "macro_ndcg10_std", "delta_vs_full"]].to_string(index=False))
    print(f"  Updated ablations.csv ({len(abl_df)} rows)")
    print(abl_df[["Ablation", "macro_ndcg10_mean", "macro_ndcg10_std", "delta_vs_full"]].to_string(index=False))

    # ── Append A6b per-query rows to ablation_per_query.csv ──────────────────
    print("\n--- Appending A6b per-query rows ---")
    df_a6b_pq = pd.DataFrame(per_query_rows_a6b)
    if abl_pq_path.exists():
        existing_pq = pd.read_csv(abl_pq_path)
        # Drop any existing A6b rows (re-run safety)
        existing_pq = existing_pq[~existing_pq["ablation"].str.startswith("A6b")]
        combined = pd.concat([existing_pq, df_a6b_pq], ignore_index=True)
    else:
        combined = df_a6b_pq
    combined.to_csv(abl_pq_path, index=False)
    print(f"  ablation_per_query.csv: {len(combined)} rows")

    # ── A6 results summary CSV ────────────────────────────────────────────────
    a6_results_rows = []
    for domain in DOMAINS:
        a6_results_rows.append({
            "system": "A6a Dense256", "domain": domain,
            "ndcg10": round(ndcg_256_dom[domain], 5),
            "recall100": round(rec_256_dom[domain], 5),
            "macro_ndcg10": round(ndcg_256_mac, 5),
            "macro_recall100": round(rec_256_mac, 5),
        })
    for domain in DOMAINS:
        a6_results_rows.append({
            "system": "A6a Dense512", "domain": domain,
            "ndcg10": round(ndcg_512_dom[domain], 5),
            "recall100": round(rec_512_dom[domain], 5),
            "macro_ndcg10": round(ndcg_512_mac, 5),
            "macro_recall100": round(rec_512_mac, 5),
        })
    for domain in DOMAINS:
        a6_results_rows.append({
            "system": "A6b Proposed512", "domain": domain,
            "ndcg10": round(a6b_domain_means[domain], 5),
            "recall100": "N/A",
            "macro_ndcg10": round(a6b_macro_mean, 5),
            "macro_recall100": "N/A",
        })
    for domain in DOMAINS:
        a6_results_rows.append({
            "system": "A6c MaxP", "domain": domain,
            "ndcg10": round(ndcg_maxp_dom[domain], 5),
            "recall100": round(rec_maxp_dom[domain], 5),
            "macro_ndcg10": round(ndcg_maxp_mac, 5),
            "macro_recall100": round(rec_maxp_mac, 5),
        })
    for domain in DOMAINS:
        a6_results_rows.append({
            "system": "A7 Without Prefix", "domain": domain,
            "ndcg10": round(ndcg_a7_dom[domain], 5),
            "recall100": round(rec_a7_dom[domain], 5),
            "macro_ndcg10": round(ndcg_a7_mac, 5),
            "macro_recall100": round(rec_a7_mac, 5),
        })

    a6_res_path = TABLES_DIR / "a6_results.csv"
    pd.DataFrame(a6_results_rows).to_csv(a6_res_path, index=False)
    print(f"\n  Saved A6 results to {a6_res_path}")

    # ── Regenerate ablation bar chart ─────────────────────────────────────────
    print("\n--- Regenerating ablation bar chart (A1-A7) ---")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart_names = [
        "Full Proposed", "A1 No Temporal", "A2 No Dense", "A3 No Lexical",
        "A4 Pointwise Logloss", "A5a Pool: BM25@50 Only", "A5b Pool: Dense@100 Only",
        "A6a Dense 512 (Frozen)", "A6b Proposed 512-token", "A6c MaxP Chunking",
        "A7 Without Query Prefix (Dense)",
    ]
    chart_df = abl_df[abl_df["Ablation"].isin(chart_names)].copy()

    # Only chart rows with numeric mean values
    chart_df = chart_df[~chart_df["macro_ndcg10_mean"].astype(str).str.startswith("[")].copy()
    chart_df["mean"] = chart_df["macro_ndcg10_mean"].astype(float)
    chart_df["std"] = chart_df["macro_ndcg10_std"].apply(
        lambda x: float(x) if x not in ("N/A", "") else 0.0
    )

    ref_m = float(abl_df[abl_df["Ablation"] == "Full Proposed"]["macro_ndcg10_mean"].iloc[0])

    colors = ["#2b5c8f"] * len(chart_df)
    # Highlight A6 bars in a different colour
    for i, name in enumerate(chart_df["Ablation"].tolist()):
        if name.startswith("A6"):
            colors[i] = "#8f5c2b"

    fig, ax = plt.subplots(figsize=(11, 5))
    x_pos = np.arange(len(chart_df))
    ax.bar(x_pos, chart_df["mean"], yerr=chart_df["std"], capsize=4,
           color=colors, edgecolor="black", alpha=0.85)
    ax.axhline(ref_m, color="red", linestyle="--", linewidth=1.2,
               label=f"Full Proposed ({ref_m:.3f})")
    short_names = [
        n.replace("Pool: ", "").replace(" (Frozen)", "").replace("-token", "")
        for n in chart_df["Ablation"]
    ]
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Macro nDCG@10 (Dev)", fontsize=11)
    ax.set_title("Ablation Study: Macro nDCG@10 (Mean ± 1 SD across seeds)",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    plt.tight_layout()

    fig_path = ROOT / "outputs" / "a2" / "figures" / "ablation_bar.pdf"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"  Saved updated bar chart to {fig_path}")

    print(f"\n{'='*80}")
    print(f"A6 ABLATION COMPLETE in {time.time()-t_total:.1f}s")
    print(f"  A6a Dense512 Macro nDCG@10 = {ndcg_512_mac:.5f} (Δ={ndcg_512_mac-ndcg_256_mac:+.5f} vs 256)")
    print(f"  A6b Proposed512 Macro nDCG@10 = {a6b_macro_mean:.5f} ± {a6b_macro_std:.5f} (Δ={a6b_macro_mean-ref_macro:+.5f} vs Full Proposed)")
    print(f"  A6c MaxP Macro nDCG@10 = {ndcg_maxp_mac:.5f} (Δ={ndcg_maxp_mac-ndcg_256_mac:+.5f} vs Dense256)")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
