"""
src/a2/candidate_pool.py
Hybrid candidate generation: builds a unified candidate pool combining
first-stage Dense and BM25 retrieval runs with deduplication.
"""
from typing import Dict, List, Tuple, Set
from collections import defaultdict


def build_hybrid_candidate_pool(
    dense_run: Dict[str, List[Tuple[str, float]]],
    bm25_run: Dict[str, List[Tuple[str, float]]],
    top_k_dense: int = 60,
    top_k_bm25: int = 60,
    max_candidates: int = 100,
) -> Dict[str, List[Dict[str, float]]]:
    """
    Combine Dense and BM25 candidate lists into a deduplicated candidate pool per query.

    Parameters
    ----------
    dense_run : {qid: [(doc_id, score), ...]}
    bm25_run  : {qid: [(doc_id, score), ...]}
    top_k_dense : Number of top candidates to take from dense retrieval
    top_k_bm25  : Number of top candidates to take from BM25 retrieval
    max_candidates : Maximum unique candidates to preserve per query (<= 100)

    Returns
    -------
    {
      qid: [
        {
          "doc_id": str,
          "dense_score": float,
          "dense_rank": int,
          "bm25_score": float,
          "bm25_rank": int,
          "source": str ("dense", "bm25", "both")
        }, ...
      ]
    }
    """
    all_qids = set(dense_run.keys()) | set(bm25_run.keys())
    candidate_pools: Dict[str, List[Dict]] = {}

    for qid in sorted(all_qids):
        d_list = dense_run.get(qid, [])[:top_k_dense]
        b_list = bm25_run.get(qid, [])[:top_k_bm25]

        # Map doc_id -> metadata
        doc_map = {}
        for rank, (doc_id, score) in enumerate(d_list, start=1):
            doc_map[doc_id] = {
                "doc_id": doc_id,
                "dense_score": float(score),
                "dense_rank": rank,
                "bm25_score": 0.0,
                "bm25_rank": 999,
                "source": "dense",
            }

        for rank, (doc_id, score) in enumerate(b_list, start=1):
            if doc_id in doc_map:
                doc_map[doc_id]["bm25_score"] = float(score)
                doc_map[doc_id]["bm25_rank"] = rank
                doc_map[doc_id]["source"] = "both"
            else:
                doc_map[doc_id] = {
                    "doc_id": doc_id,
                    "dense_score": 0.0,
                    "dense_rank": 999,
                    "bm25_score": float(score),
                    "bm25_rank": rank,
                    "source": "bm25",
                }

        # Sort candidates deterministically: prioritizing those appearing in both,
        # then by minimum reciprocal rank
        def sort_key(item):
            # Reciprocal rank sum for sorting pool candidates
            r_dense = 1.0 / item["dense_rank"] if item["dense_rank"] < 999 else 0.0
            r_bm25 = 1.0 / item["bm25_rank"] if item["bm25_rank"] < 999 else 0.0
            is_both = 1.0 if item["source"] == "both" else 0.0
            # Higher score first -> sort by negative
            return -(is_both * 2.0 + r_dense + 0.5 * r_bm25), item["doc_id"]

        sorted_candidates = sorted(doc_map.values(), key=sort_key)[:max_candidates]
        candidate_pools[qid] = sorted_candidates

    return candidate_pools
