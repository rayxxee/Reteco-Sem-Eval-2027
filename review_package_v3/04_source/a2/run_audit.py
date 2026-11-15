"""
src/a2/run_audit.py
Full audit of Assignment 1 baselines, dataset statistics, RRF fix, and recall ceilings.
Adheres strictly to Rules 1-7.
"""
import sys
import os
import json
import re
import math
from pathlib import Path
from typing import Dict, List, Set, Tuple, Any

import numpy as np
import pandas as pd
import pytrec_eval

# Paths
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_queries_1a, load_qrels
from src.evaluate import read_trec_run, evaluate_run, pytrec_evaluate
from src.a2.evaluate_a2 import evaluate_retrieval_run, write_trec_run_file

DOMAINS = ["quant", "law", "workplace"]
DATA_ROOT = ROOT / "data" / "raw" / "track1_tempo"
OUT_A1 = ROOT / "outputs"
OUT_A2_TABLES = ROOT / "outputs" / "a2" / "tables"
OUT_A2_RUNS = ROOT / "outputs" / "a2" / "runs"
OUT_A2_TABLES.mkdir(parents=True, exist_ok=True)
OUT_A2_RUNS.mkdir(parents=True, exist_ok=True)

_WORD_REGEX = re.compile(r"\w+")

def tokenize_words(text: str) -> Set[str]:
    return set(_WORD_REGEX.findall(text.lower())) if text else set()

def whitespace_token_count(text: str) -> int:
    return len(text.split()) if text else 0


def audit_task1_rrf_fix():
    print("=" * 60)
    print("TASK 1: AUDIT & FIX HYBRID RRF")
    print("=" * 60)
    
    k_rrf = 60
    rrf_records = []
    
    # Reported numbers from report/08_results.tex
    reported_rrf = {
        "quant": 0.0022,
        "law": 0.0467,
        "workplace": 0.0124,
    }
    
    macro_bm25 = []
    macro_dense = []
    macro_rrf_rep = []
    macro_rrf_fix = []
    
    for domain in DOMAINS:
        qrels = load_qrels(DATA_ROOT / domain, "dev")
        bm25_p = OUT_A1 / "runs" / f"bm25_official_{domain}_dev.trec"
        dense_p = OUT_A1 / "runs" / f"dense_{domain}_dev.trec"
        
        bm25_lists = read_trec_run(bm25_p)
        dense_lists = read_trec_run(dense_p)
        
        bm25_eval = evaluate_retrieval_run(read_trec_run_file_a2(bm25_p), qrels)
        dense_eval = evaluate_retrieval_run(read_trec_run_file_a2(dense_p), qrels)
        
        # Build 1-based ranks
        bm25_ranks = {qid: {d: i+1 for i, d in enumerate(docs)} for qid, docs in bm25_lists.items()}
        dense_ranks = {qid: {d: i+1 for i, d in enumerate(docs)} for qid, docs in dense_lists.items()}
        
        all_qids = sorted(set(dense_lists.keys()) | set(bm25_lists.keys()))
        hybrid_run = {}
        for qid in all_qids:
            d_ranked = dense_lists.get(qid, [])
            b_ranks = bm25_ranks.get(qid, {})
            d_ranks_map = dense_ranks.get(qid, {})
            
            # Combine all candidate documents
            all_cands = set(d_ranked) | set(b_ranks.keys())
            scores = {}
            for d in all_cands:
                score = 0.0
                if d in d_ranks_map:
                    score += 1.0 / (k_rrf + d_ranks_map[d])
                if d in b_ranks:
                    score += 1.0 / (k_rrf + b_ranks[d])
                scores[d] = score
                
            sorted_docs = sorted(scores.items(), key=lambda x: -x[1])[:100]
            hybrid_run[qid] = sorted_docs
            
        # Write fixed run
        write_trec_run_file(OUT_A2_RUNS / f"rrf_fixed_{domain}_dev.trec", hybrid_run, run_id="rrf_fixed_bm25_dense")
        
        # Evaluate fixed run
        rrf_eval = evaluate_retrieval_run(hybrid_run, qrels)
        
        b_ndcg = bm25_eval["ndcg_cut_10"]
        d_ndcg = dense_eval["ndcg_cut_10"]
        r_rep = reported_rrf[domain]
        r_fix = rrf_eval["ndcg_cut_10"]
        
        macro_bm25.append(b_ndcg)
        macro_dense.append(d_ndcg)
        macro_rrf_rep.append(r_rep)
        macro_rrf_fix.append(r_fix)
        
        rrf_records.append({
            "Domain": domain,
            "BM25_nDCG10": round(b_ndcg, 5),
            "Dense_nDCG10": round(d_ndcg, 5),
            "RRF_Reported_nDCG10": round(r_rep, 5),
            "RRF_Fixed_nDCG10": round(r_fix, 5),
            "Delta_Fixed_vs_Reported": round(r_fix - r_rep, 5),
            "Delta_Fixed_vs_Dense": round(r_fix - d_ndcg, 5),
        })
        print(f"[{domain}] BM25={b_ndcg:.4f} | Dense={d_ndcg:.4f} | Reported RRF={r_rep:.4f} | Fixed RRF={r_fix:.4f}")

    # Add Macro row
    rrf_records.append({
        "Domain": "Macro",
        "BM25_nDCG10": round(float(np.mean(macro_bm25)), 5),
        "Dense_nDCG10": round(float(np.mean(macro_dense)), 5),
        "RRF_Reported_nDCG10": round(float(np.mean(macro_rrf_rep)), 5),
        "RRF_Fixed_nDCG10": round(float(np.mean(macro_rrf_fix)), 5),
        "Delta_Fixed_vs_Reported": round(float(np.mean(macro_rrf_fix) - np.mean(macro_rrf_rep)), 5),
        "Delta_Fixed_vs_Dense": round(float(np.mean(macro_rrf_fix) - np.mean(macro_dense)), 5),
    })
    
    df_rrf = pd.DataFrame(rrf_records)
    df_rrf.to_csv(OUT_A2_TABLES / "rrf_fixed.csv", index=False)
    print(f"\nSaved fixed RRF table to {OUT_A2_TABLES / 'rrf_fixed.csv'}")
    print(df_rrf.to_string(index=False))
    return df_rrf


def read_trec_run_file_a2(path: Path) -> Dict[str, List[Tuple[str, float]]]:
    from collections import defaultdict
    run = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6:
                run[parts[0]].append((parts[2], float(parts[4])))
    return dict(run)


def audit_task2_dataset_statistics():
    print("\n" + "=" * 60)
    print("TASK 2: RECOMPUTE DATASET STATISTICS STRAIGHT FROM DATA")
    print("=" * 60)
    
    stats_records = []
    
    # Fix random seed for reproducible negative sampling
    rng = np.random.RandomState(42)
    
    for domain in DOMAINS:
        d_dir = DATA_ROOT / domain
        
        # Load corpus
        doc_ids, doc_texts = load_corpus(d_dir)
        corpus_size = len(doc_ids)
        doc_lengths_ws = [whitespace_token_count(t) for t in doc_texts]
        med_doc_len_ws = float(np.median(doc_lengths_ws))
        mean_doc_len_ws = float(np.mean(doc_lengths_ws))
        
        # Load queries
        train_queries = load_queries_1a(d_dir, "train")
        dev_queries = load_queries_1a(d_dir, "dev")
        n_train_q = len(train_queries)
        n_dev_q = len(dev_queries)
        
        all_queries = train_queries + dev_queries
        query_lengths_ws = [whitespace_token_count(q["query"]) for q in all_queries]
        med_q_len_ws = float(np.median(query_lengths_ws))
        mean_q_len_ws = float(np.mean(query_lengths_ws))
        
        # Load Qrels
        train_qrels = load_qrels(d_dir, "train")
        dev_qrels = load_qrels(d_dir, "dev")
        all_qrels = {**train_qrels, **dev_qrels}
        
        gold_counts = [len(docs) for docs in all_qrels.values()]
        min_gold = int(np.min(gold_counts)) if gold_counts else 0
        med_gold = float(np.median(gold_counts)) if gold_counts else 0.0
        max_gold = int(np.max(gold_counts)) if gold_counts else 0
        
        # Jaccard overlap: query vs gold docs and query vs random docs
        doc_id_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}
        
        # Pre-tokenize all gold documents for this domain (only a few dozen)
        all_gold_ids = set()
        for gset in all_qrels.values():
            all_gold_ids.update(gset)
        gold_tokens_map = {gid: tokenize_words(doc_texts[doc_id_to_idx[gid]]) for gid in all_gold_ids if gid in doc_id_to_idx}
        
        gold_jaccards = []
        random_jaccards = []
        
        # Sample 50 random documents per query for random overlap baseline
        for q in all_queries:
            qid = q["id"]
            q_tokens = tokenize_words(q["query"])
            if not q_tokens:
                continue
            
            gold_ids = all_qrels.get(qid, set())
            for gid in gold_ids:
                if gid in gold_tokens_map:
                    d_tokens = gold_tokens_map[gid]
                    inter = len(q_tokens & d_tokens)
                    union = len(q_tokens | d_tokens)
                    if union > 0:
                        gold_jaccards.append(inter / union)
                        
            # Sample random docs on the fly
            rand_indices = rng.choice(corpus_size, size=min(50, corpus_size), replace=False)
            for r_idx in rand_indices:
                r_doc_id = doc_ids[r_idx]
                if r_doc_id in gold_ids:
                    continue
                d_tokens = tokenize_words(doc_texts[r_idx])
                inter = len(q_tokens & d_tokens)
                union = len(q_tokens | d_tokens)
                if union > 0:
                    random_jaccards.append(inter / union)
                    
        med_gold_jaccard = float(np.median(gold_jaccards)) if gold_jaccards else 0.0
        med_rand_jaccard = float(np.median(random_jaccards)) if random_jaccards else 0.0
        
        stats_records.append({
            "Domain": domain,
            "Corpus_Size": corpus_size,
            "Train_Queries": n_train_q,
            "Dev_Queries": n_dev_q,
            "Total_Queries": n_train_q + n_dev_q,
            "Median_Query_Len_WS": round(med_q_len_ws, 1),
            "Mean_Query_Len_WS": round(mean_q_len_ws, 1),
            "Median_Doc_Len_WS": round(med_doc_len_ws, 1),
            "Mean_Doc_Len_WS": round(mean_doc_len_ws, 1),
            "Min_Gold_Per_Query": min_gold,
            "Median_Gold_Per_Query": med_gold,
            "Max_Gold_Per_Query": max_gold,
            "Median_Jaccard_Gold": round(med_gold_jaccard, 4),
            "Median_Jaccard_Random": round(med_rand_jaccard, 4),
        })
        print(f"[{domain}] Corpus: {corpus_size:,} | Queries: {n_train_q} tr + {n_dev_q} dev | Med Q Len: {med_q_len_ws:.1f} | Med Doc Len: {med_doc_len_ws:.1f} | Gold Jaccard: {med_gold_jaccard:.4f} | Rand Jaccard: {med_rand_jaccard:.4f}")
        del doc_texts, doc_ids, doc_id_to_idx, gold_tokens_map
        import gc
        gc.collect()

    df_stats = pd.DataFrame(stats_records)
    df_stats.to_csv(OUT_A2_TABLES / "dataset_stats_recomputed.csv", index=False)
    print(f"\nSaved recomputed stats to {OUT_A2_TABLES / 'dataset_stats_recomputed.csv'}")
    return df_stats


def audit_task3_per_query_scores():
    print("\n" + "=" * 60)
    print("TASK 3: RECOMPUTE DEV PER-QUERY NDCG@10 FOR ALL A1 MODELS")
    print("=" * 60)
    
    rows = []
    models = {
        "BM25": "bm25_official_{domain}_dev.trec",
        "TF-IDF": "tfidf_{domain}_dev.trec",
        "LightGBM-Reranker": "reranker_{domain}_dev.trec",
        "Dense (bge-small)": "dense_{domain}_dev.trec",
    }
    
    for domain in DOMAINS:
        qrels = load_qrels(DATA_ROOT / domain, "dev")
        for model_name, file_pattern in models.items():
            p = OUT_A1 / "runs" / file_pattern.format(domain=domain)
            if not p.exists():
                print(f"Warning: file {p} does not exist!")
                continue
            run_dict = read_trec_run_file_a2(p)
            res = evaluate_retrieval_run(run_dict, qrels)
            per_q = res["per_query"]
            for qid in sorted(qrels.keys()):
                score = per_q.get(qid, {}).get("ndcg_cut_10", 0.0)
                rows.append({
                    "domain": domain,
                    "query_id": qid,
                    "model": model_name,
                    "ndcg10": round(float(score), 5),
                })
                
    df_pq = pd.DataFrame(rows)
    df_pq.to_csv(OUT_A2_TABLES / "assignment1_per_query.csv", index=False)
    print(f"Saved {len(df_pq)} per-query scores to {OUT_A2_TABLES / 'assignment1_per_query.csv'}")
    return df_pq


def audit_task4_bm25_recall():
    print("\n" + "=" * 60)
    print("TASK 4: COMPUTE BM25 RECALL@50 AND RECALL@100 PER DOMAIN")
    print("=" * 60)
    
    records = []
    macro_r50_list = []
    macro_r100_list = []
    
    for domain in DOMAINS:
        qrels = load_qrels(DATA_ROOT / domain, "dev")
        p = OUT_A1 / "runs" / f"bm25_official_{domain}_dev.trec"
        run_lists = read_trec_run(p)
        
        total_rel_docs = sum(len(docs) for docs in qrels.values())
        
        # Per query recalls
        q_r50 = []
        q_r100 = []
        micro_hits_50 = 0
        micro_hits_100 = 0
        
        for qid, rel_set in qrels.items():
            retrieved = run_lists.get(qid, [])
            top50 = set(retrieved[:50])
            top100 = set(retrieved[:100])
            
            hits_50 = len(top50 & rel_set)
            hits_100 = len(top100 & rel_set)
            
            micro_hits_50 += hits_50
            micro_hits_100 += hits_100
            
            q_r50.append(hits_50 / len(rel_set) if rel_set else 0.0)
            q_r100.append(hits_100 / len(rel_set) if rel_set else 0.0)
            
        macro_r50 = float(np.mean(q_r50)) if q_r50 else 0.0
        macro_r100 = float(np.mean(q_r100)) if q_r100 else 0.0
        micro_r50 = micro_hits_50 / total_rel_docs if total_rel_docs else 0.0
        micro_r100 = micro_hits_100 / total_rel_docs if total_rel_docs else 0.0
        
        macro_r50_list.append(macro_r50)
        macro_r100_list.append(macro_r100)
        
        records.append({
            "Domain": domain,
            "Dev_Queries": len(qrels),
            "Total_Gold_Docs": total_rel_docs,
            "BM25_Recall@50_Macro": round(macro_r50, 5),
            "BM25_Recall@50_Micro": round(micro_r50, 5),
            "BM25_Recall@100_Macro": round(macro_r100, 5),
            "BM25_Recall@100_Micro": round(micro_r100, 5),
        })
        print(f"[{domain}] Dev Queries: {len(qrels)} | Gold Docs: {total_rel_docs} | BM25 Recall@50: Macro={macro_r50:.2%}, Micro={micro_r50:.2%} | Recall@100: Macro={macro_r100:.2%}, Micro={micro_r100:.2%}")

    records.append({
        "Domain": "Macro",
        "Dev_Queries": sum(r["Dev_Queries"] for r in records),
        "Total_Gold_Docs": sum(r["Total_Gold_Docs"] for r in records),
        "BM25_Recall@50_Macro": round(float(np.mean(macro_r50_list)), 5),
        "BM25_Recall@50_Micro": round(float(np.mean([r["BM25_Recall@50_Micro"] for r in records[:-1]])), 5),
        "BM25_Recall@100_Macro": round(float(np.mean(macro_r100_list)), 5),
        "BM25_Recall@100_Micro": round(float(np.mean([r["BM25_Recall@100_Micro"] for r in records[:-1]])), 5),
    })
    
    df_recall = pd.DataFrame(records)
    df_recall.to_csv(OUT_A2_TABLES / "bm25_candidate_pool_recall.csv", index=False)
    print(f"\nSaved BM25 recall table to {OUT_A2_TABLES / 'bm25_candidate_pool_recall.csv'}")
    print(df_recall.to_string(index=False))
    return df_recall


if __name__ == "__main__":
    df_rrf = audit_task1_rrf_fix()
    df_stats = audit_task2_dataset_statistics()
    df_pq = audit_task3_per_query_scores()
    df_recall = audit_task4_bm25_recall()
    print("\nAll audit tasks executed successfully.")
