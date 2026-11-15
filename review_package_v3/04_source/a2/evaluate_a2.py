"""
src/a2/evaluate_a2.py
Official evaluation metrics via pytrec_eval with pure-Python cross-check.
Exports 6-column TREC run files (top 100, deduplicated).
"""
import math
from pathlib import Path
from typing import Dict, List, Tuple, Set, Any
from collections import defaultdict

import pytrec_eval


# ── Pure-Python reference (cross-check) ────────────────────────────────────────

def dcg_at_k(ranked_docs: List[str], relevant: Set[str], k: int = 10) -> float:
    gain = 0.0
    for i, doc in enumerate(ranked_docs[:k], start=1):
        if doc in relevant:
            gain += 1.0 / math.log2(i + 1)
    return gain


def ideal_dcg_at_k(relevant: Set[str], k: int = 10) -> float:
    n = min(len(relevant), k)
    return sum(1.0 / math.log2(i + 1) for i in range(1, n + 1))


def ndcg_at_k(ranked_docs: List[str], relevant: Set[str], k: int = 10) -> float:
    idcg = ideal_dcg_at_k(relevant, k)
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(ranked_docs, relevant, k) / idcg


# ── Official pytrec_eval evaluation ───────────────────────────────────────────

def evaluate_retrieval_run(
    run_dict: Dict[str, List[Tuple[str, float]]],
    qrels_dict: Dict[str, Set[str]],
    run_id: str = "run",
) -> Dict[str, Any]:
    """
    Compute official metrics using pytrec_eval:
      - ndcg_cut_10 (Official Metric)
      - map_cut_10
      - recall_10
      - recip_rank (MRR)
    Also validates against pure-Python nDCG@10.

    Parameters
    ----------
    run_dict : {qid: [(doc_id, score), ...]}
    qrels_dict : {qid: {relevant_doc_id, ...}}

    Returns
    -------
    dict with macro averages, per-query metrics, and cross-check status
    """
    # Build pytrec qrels: {qid: {doc_id: 1}}
    qrels_pt = {qid: {d: 1 for d in docs} for qid, docs in qrels_dict.items()}

    # Build pytrec run: {qid: {doc_id: score}}
    run_pt = {}
    for qid, items in run_dict.items():
        # Ensure distinct docs and preserve sorted descending order
        seen = set()
        run_pt[qid] = {}
        for rank, (doc_id, score) in enumerate(items, start=1):
            if doc_id not in seen:
                seen.add(doc_id)
                # pytrec_eval sorts by score; provide decaying tie-breaker if needed
                run_pt[qid][doc_id] = float(score if score != 0.0 else (1000 - rank) * 1e-4)

    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels_pt, {"ndcg_cut_10", "map_cut_10", "recall_10", "recip_rank"}
    )
    query_scores = evaluator.evaluate(run_pt)

    # Average metrics over all queries present in qrels
    all_qids = [qid for qid in qrels_dict.keys() if qid in query_scores]
    n_queries = len(all_qids)

    if n_queries == 0:
        return {
            "ndcg_cut_10": 0.0,
            "map_cut_10": 0.0,
            "recall_10": 0.0,
            "recip_rank": 0.0,
            "num_queries": 0,
            "per_query": {},
            "cross_check_diff": 0.0,
        }

    macro_ndcg = sum(query_scores[q]["ndcg_cut_10"] for q in all_qids) / n_queries
    macro_map = sum(query_scores[q]["map_cut_10"] for q in all_qids) / n_queries
    macro_recall = sum(query_scores[q]["recall_10"] for q in all_qids) / n_queries
    macro_mrr = sum(query_scores[q]["recip_rank"] for q in all_qids) / n_queries

    # Cross-check with pure-Python nDCG@10
    pure_ndcgs = []
    for q in all_qids:
        docs = [d for d, _ in run_dict.get(q, [])]
        rel = qrels_dict.get(q, set())
        pure_ndcgs.append(ndcg_at_k(docs, rel, k=10))
    pure_macro = sum(pure_ndcgs) / n_queries if n_queries else 0.0
    cross_check_diff = abs(macro_ndcg - pure_macro)

    return {
        "ndcg_cut_10": round(float(macro_ndcg), 5),
        "map_cut_10": round(float(macro_map), 5),
        "recall_10": round(float(macro_recall), 5),
        "recip_rank": round(float(macro_mrr), 5),
        "num_queries": n_queries,
        "per_query": {q: query_scores[q] for q in all_qids},
        "pure_python_ndcg10": round(float(pure_macro), 5),
        "cross_check_diff": round(float(cross_check_diff), 6),
    }


# ── TREC Run File Writer (Rule 5) ─────────────────────────────────────────────

def write_trec_run_file(
    output_path: Path | str,
    run_dict: Dict[str, List[Tuple[str, float]]],
    run_id: str = "reteco_a2",
    top_k: int = 100,
) -> None:
    """
    Write standard 6-column TREC run format:
      query_id Q0 document_id rank score run_id
    Deduplicates document IDs and retains top 100 per query.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for qid in sorted(run_dict.keys()):
            seen = set()
            rank = 1
            for doc_id, score in run_dict[qid]:
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                f.write(f"{qid}\tQ0\t{doc_id}\t{rank}\t{score:.6f}\t{run_id}\n")
                rank += 1
                if rank > top_k:
                    break


def read_trec_run_file(path: Path | str) -> Dict[str, List[Tuple[str, float]]]:
    """Read a 6-column TREC run file."""
    run = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            qid, _, docid, rank, score, _ = parts
            run[qid].append((docid, float(score)))
    return dict(run)
