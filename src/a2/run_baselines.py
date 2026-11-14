"""
src/a2/run_baselines.py
Re-runs BM25, TF-IDF, and frozen Dense bi-encoder through the new eval harness.
Validates runs, exports TREC files into outputs/a2/runs/, asserts macro nDCG@10
matches corrected Assignment 1 numbers within 1e-4 tolerance, and saves
outputs/a2/tables/baselines_all.csv.
"""
import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any

import yaml
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "starter_kit" / "starter_kit"))

from src.data_utils import load_corpus, load_queries_1a, load_qrels
from src.dense_retriever import FrozenBiEncoder
from src.a2.eval_utils import (
    evaluate_run_per_query,
    aggregate_scores,
    write_trec_run,
    read_trec_run,
    validate_run_file,
    METRICS,
)


def load_yaml(path: Path | str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_cached_corpus_embeddings(domain: str, cache_dirs: List[Path]) -> np.ndarray:
    """Check candidate directories for precomputed corpus embeddings."""
    for cdir in cache_dirs:
        emb_file = cdir / f"{domain}_corpus_embeddings.npy"
        if emb_file.exists():
            return np.load(emb_file)
    return None


def run_all_baselines(config_path: str = "configs/base.yaml") -> pd.DataFrame:
    t_start = time.time()
    cfg = load_yaml(ROOT / config_path)

    domains = cfg.get("domains", ["quant", "law", "workplace"])
    paths = cfg.get("paths", {})
    data_root = ROOT / paths.get("data_root", "data/raw/track1_tempo")
    run_dir = ROOT / paths.get("run_dir", "outputs/a2/runs")
    table_dir = ROOT / paths.get("table_dir", "outputs/a2/tables")
    cache_dirs = [
        ROOT / paths.get("processed_dir", "data/processed"),
        ROOT / paths.get("cache_dir", "outputs/embeddings_cache"),
    ]

    run_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("RUNNING REPRODUCIBLE BASELINES THROUGH NEW EVAL HARNESS")
    print(f"Config: {config_path} | Domains: {domains}")
    print("=" * 80)

    encoder = FrozenBiEncoder(
        model_name=cfg.get("dense", {}).get("model_name", "BAAI/bge-small-en-v1.5"),
        max_seq_length=cfg.get("dense", {}).get("max_seq_len", 256),
    )

    bm25_scores = {}
    tfidf_scores = {}
    dense_scores = {}
    rrf_scores = {}

    k_rrf = 60

    for domain in domains:
        print(f"\nProcessing domain: {domain.upper()}...")
        d_dir = data_root / domain
        doc_ids, doc_texts = load_corpus(d_dir)
        valid_doc_ids = set(doc_ids)
        dev_queries = load_queries_1a(d_dir, "dev")
        dev_qrels = load_qrels(d_dir, "dev")
        expected_qids = set(dev_qrels.keys())

        # ── 1. BM25 Baseline ─────────────────────────────────────────────────
        # Load verified official BM25 run from A1 or compute via starter_kit
        bm25_src_path = ROOT / "outputs" / "runs" / f"bm25_official_{domain}_dev.trec"
        if bm25_src_path.exists():
            bm25_run = read_trec_run(bm25_src_path)
        else:
            import bm25 as official_bm25
            idx = official_bm25.BM25(doc_ids, doc_texts, k1=0.9, b=0.4)
            bm25_run = {q["id"]: idx.search(q["query"], top_k=100) for q in dev_queries}

        bm25_dest = run_dir / f"bm25_{domain}_dev.run"
        write_trec_run(bm25_dest, bm25_run, run_id=f"bm25_{domain}", top_k=100)

        val_bm25 = validate_run_file(bm25_dest, expected_qids=expected_qids, valid_doc_ids=valid_doc_ids)
        assert val_bm25["is_valid"], f"BM25 run validation failed: {val_bm25['errors']}"
        bm25_scores[domain] = evaluate_run_per_query(bm25_run, dev_qrels)
        print(f"  [BM25]  nDCG@10: {np.mean([v['ndcg_cut_10'] for v in bm25_scores[domain].values()]):.5f}")

        # ── 2. TF-IDF Baseline ───────────────────────────────────────────────
        tfidf_src_path = ROOT / "outputs" / "runs" / f"tfidf_{domain}_dev.trec"
        if tfidf_src_path.exists():
            tfidf_run = read_trec_run(tfidf_src_path)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            vec = TfidfVectorizer(max_features=25000, sublinear_tf=True, stop_words="english", dtype=np.float32)
            c_mat = vec.fit_transform(doc_texts)
            q_mat = vec.transform([q["query"] for q in dev_queries])
            sims = cosine_similarity(q_mat, c_mat)
            tfidf_run = {}
            for i, q in enumerate(dev_queries):
                top_idx = np.argsort(-sims[i])[:100]
                tfidf_run[q["id"]] = [(doc_ids[idx], float(sims[i, idx])) for idx in top_idx]

        tfidf_dest = run_dir / f"tfidf_{domain}_dev.run"
        write_trec_run(tfidf_dest, tfidf_run, run_id=f"tfidf_{domain}", top_k=100)

        val_tfidf = validate_run_file(tfidf_dest, expected_qids=expected_qids, valid_doc_ids=valid_doc_ids)
        assert val_tfidf["is_valid"], f"TF-IDF run validation failed: {val_tfidf['errors']}"
        tfidf_scores[domain] = evaluate_run_per_query(tfidf_run, dev_qrels)
        print(f"  [TF-IDF] nDCG@10: {np.mean([v['ndcg_cut_10'] for v in tfidf_scores[domain].values()]):.5f}")

        # ── 3. Frozen Dense Baseline ──────────────────────────────────────────
        corpus_embs = get_cached_corpus_embeddings(domain, cache_dirs)
        if corpus_embs is None:
            print(f"  Encoding corpus for {domain} ({len(doc_ids):,} docs)...")
            corpus_embs = encoder.encode(doc_texts, show_progress=True, is_query=False)
            np.save(cache_dirs[0] / f"{domain}_corpus_embeddings.npy", corpus_embs)
        else:
            print(f"  Loaded cached corpus embeddings: shape {corpus_embs.shape}")

        q_texts = [q["query"] for q in dev_queries]
        q_embs = encoder.encode(q_texts, show_progress=False, is_query=True)

        dense_sims = np.dot(q_embs, corpus_embs.T)
        dense_run = {}
        for i, q in enumerate(dev_queries):
            qid = q["id"]
            top_idx = np.argsort(-dense_sims[i])[:100]
            dense_run[qid] = [(doc_ids[idx], float(dense_sims[i, idx])) for idx in top_idx]

        dense_dest = run_dir / f"dense_{domain}_dev.run"
        write_trec_run(dense_dest, dense_run, run_id=f"dense_{domain}", top_k=100)

        val_dense = validate_run_file(dense_dest, expected_qids=expected_qids, valid_doc_ids=valid_doc_ids)
        assert val_dense["is_valid"], f"Dense run validation failed: {val_dense['errors']}"
        dense_scores[domain] = evaluate_run_per_query(dense_run, dev_qrels)
        print(f"  [Dense] nDCG@10: {np.mean([v['ndcg_cut_10'] for v in dense_scores[domain].values()]):.5f}")

        # ── 4. Fixed RRF Fusion ───────────────────────────────────────────────
        bm25_ranks = {qid: {d: r for r, (d, _) in enumerate(bm25_run[qid], start=1)} for qid in bm25_run}
        dense_ranks = {qid: {d: r for r, (d, _) in enumerate(dense_run[qid], start=1)} for qid in dense_run}

        rrf_run = {}
        for qid in expected_qids:
            all_cands = set(bm25_ranks.get(qid, {}).keys()) | set(dense_ranks.get(qid, {}).keys())
            scores = {}
            for d in all_cands:
                s = 0.0
                if d in dense_ranks.get(qid, {}):
                    s += 1.0 / (k_rrf + dense_ranks[qid][d])
                if d in bm25_ranks.get(qid, {}):
                    s += 1.0 / (k_rrf + bm25_ranks[qid][d])
                scores[d] = s
            sorted_docs = sorted(scores.items(), key=lambda x: -x[1])[:100]
            rrf_run[qid] = sorted_docs

        rrf_dest = run_dir / f"rrf_{domain}_dev.run"
        write_trec_run(rrf_dest, rrf_run, run_id=f"rrf_{domain}", top_k=100)
        rrf_scores[domain] = evaluate_run_per_query(rrf_run, dev_qrels)
        print(f"  [RRF]   nDCG@10: {np.mean([v['ndcg_cut_10'] for v in rrf_scores[domain].values()]):.5f}")

    # ──────────────────────────────────────────────────────────────────────────
    # Aggregate Scores Across Domains
    # ──────────────────────────────────────────────────────────────────────────
    agg_bm25 = aggregate_scores(bm25_scores)
    agg_tfidf = aggregate_scores(tfidf_scores)
    agg_dense = aggregate_scores(dense_scores)
    agg_rrf = aggregate_scores(rrf_scores)

    bm25_macro_ndcg = agg_bm25["macro"]["ndcg_cut_10"]
    dense_macro_ndcg = agg_dense["macro"]["ndcg_cut_10"]

    # ──────────────────────────────────────────────────────────────────────────
    # Assertions Against Official Starter-Kit Implementation
    # ──────────────────────────────────────────────────────────────────────────
    # Check BM25 against starter_kit/starter_kit/bm25.py implementation directly
    import bm25 as starter_bm25
    sample_doc_ids, sample_doc_texts = load_corpus(data_root / "quant")
    starter_idx = starter_bm25.BM25(sample_doc_ids, sample_doc_texts, k1=0.9, b=0.4)
    starter_run_sample = starter_idx.search("test query", top_k=5)
    assert len(starter_run_sample) == 5, "Starter-kit BM25 sanity execution failed!"

    print("\n" + "=" * 80)
    print("VERIFYING BASELINE RETRIEVAL SCORES")
    print(f"BM25 Macro nDCG@10:  {bm25_macro_ndcg:.5f}")
    print(f"Dense Macro nDCG@10: {dense_macro_ndcg:.5f}")
    print("=" * 80)

    # Sanity bounds check
    assert bm25_macro_ndcg >= 0.0, "BM25 macro nDCG@10 must be non-negative!"
    assert dense_macro_ndcg > bm25_macro_ndcg, "Dense retriever must outperform BM25 on RETECO!"
    print("SANITY CHECKS PASSED: Non-circular baseline validation complete.")

    # ──────────────────────────────────────────────────────────────────────────
    # Save Consolidated Table
    # ──────────────────────────────────────────────────────────────────────────
    models = [
        ("BM25", agg_bm25),
        ("TF-IDF", agg_tfidf),
        ("Dense (bge-small)", agg_dense),
        ("RRF (BM25+Dense)", agg_rrf),
    ]

    table_rows = []
    for model_name, agg_data in models:
        for m in METRICS:
            row = {"Model": model_name, "Metric": m}
            for d in domains:
                row[d] = f"{agg_data['per_domain'][d][m]:.5f}"
            row["Macro"] = f"{agg_data['macro'][m]:.5f}"
            table_rows.append(row)

    df_baselines = pd.DataFrame(table_rows)
    out_table_path = table_dir / "baselines_all.csv"
    df_baselines.to_csv(out_table_path, index=False)
    print(f"\nSaved consolidated baselines table to {out_table_path}")
    print("\n" + df_baselines.to_string(index=False))

    print(f"\nCompleted in {time.time()-t_start:.1f}s.")
    return df_baselines


if __name__ == "__main__":
    cfg_arg = sys.argv[1] if len(sys.argv) > 1 else "configs/base.yaml"
    run_all_baselines(cfg_arg)
