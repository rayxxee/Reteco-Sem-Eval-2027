"""
src/a2/eval_utils.py
Evaluation harness, aggregation, TREC run I/O, and run validation for Assignment 2.
"""
import math
from pathlib import Path
from typing import Dict, List, Tuple, Set, Any, Union
from collections import defaultdict

import pytrec_eval
import numpy as np


METRICS = ["ndcg_cut_10", "map_cut_10", "recall_10", "recip_rank"]


def evaluate_run_per_query(
    run: Dict[str, Union[List[Tuple[str, float]], List[str]]],
    qrels: Dict[str, Union[Set[str], Dict[str, int]]],
    metrics: List[str] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate retrieval run using pytrec_eval and return metrics per query.

    Parameters
    ----------
    run : {qid: [(doc_id, score), ...]} OR {qid: [doc_id, ...]}
    qrels : {qid: {doc_id, ...}} OR {qid: {doc_id: rel_int}}

    Returns
    -------
    {qid: {"ndcg_cut_10": float, "map_cut_10": float, "recall_10": float, "recip_rank": float}}
    """
    # 1. Format qrels for pytrec_eval
    qrels_pt: Dict[str, Dict[str, int]] = {}
    for qid, rel_data in qrels.items():
        if isinstance(rel_data, dict):
            qrels_pt[str(qid)] = {str(d): int(r) for d, r in rel_data.items()}
        else:
            qrels_pt[str(qid)] = {str(d): 1 for d in rel_data}

    # 2. Format run for pytrec_eval
    run_pt: Dict[str, Dict[str, float]] = {}
    for qid in qrels_pt.keys():
        ranked_items = run.get(qid, [])
        run_pt[str(qid)] = {}
        seen = set()
        # Only synthesize rank-decaying scores when bare doc IDs are provided
        # or when every scored item for the query has an exact 0.0 score.
        has_tuples = any(isinstance(it, (tuple, list)) for it in ranked_items)
        all_zero_scores = has_tuples and all(
            float(it[1]) == 0.0 for it in ranked_items if isinstance(it, (tuple, list))
        )
        for rank, item in enumerate(ranked_items, start=1):
            if isinstance(item, tuple) or isinstance(item, list):
                doc_id, score = item[0], float(item[1])
            else:
                doc_id = str(item)
                score = float(len(ranked_items) - rank + 1)

            if doc_id not in seen:
                seen.add(doc_id)
                if all_zero_scores:
                    effective_score = float(len(ranked_items) - rank + 1)
                else:
                    effective_score = score
                run_pt[str(qid)][str(doc_id)] = effective_score

    # 3. Evaluate with pytrec_eval
    active_metrics = list(metrics) if metrics is not None else list(METRICS)
    evaluator = pytrec_eval.RelevanceEvaluator(qrels_pt, set(active_metrics))
    eval_results = evaluator.evaluate(run_pt)

    # 4. Populate missing queries with 0.0 if not returned
    per_query_metrics: Dict[str, Dict[str, float]] = {}
    for qid in qrels_pt.keys():
        q_scores = eval_results.get(str(qid), {})
        per_query_metrics[str(qid)] = {
            m: round(float(q_scores.get(m, 0.0)), 5) for m in active_metrics
        }

    return per_query_metrics


def aggregate_scores(
    domain_per_query_scores: Dict[str, Dict[str, Dict[str, float]]],
    metrics: List[str] = None,
) -> Dict[str, Any]:
    """
    Aggregate per-query metric scores to per-domain means, then compute unweighted macro mean.

    Parameters
    ----------
    domain_per_query_scores : {domain: {qid: {metric: score}}}

    Returns
    -------
    {
      "per_domain": {domain: {metric: mean_score}},
      "macro": {metric: macro_mean_score}
    }
    """
    active_metrics = list(metrics) if metrics is not None else list(METRICS)
    per_domain: Dict[str, Dict[str, float]] = {}

    for domain, queries_dict in domain_per_query_scores.items():
        per_domain[domain] = {}
        n_queries = len(queries_dict)
        for m in active_metrics:
            if n_queries > 0:
                vals = [queries_dict[q][m] for q in queries_dict]
                mean_val = float(np.mean(vals))
            else:
                mean_val = 0.0
            per_domain[domain][m] = round(mean_val, 5)

    # Compute Macro across domains
    domains = list(domain_per_query_scores.keys())
    macro: Dict[str, float] = {}
    for m in active_metrics:
        if domains:
            vals = [per_domain[d][m] for d in domains]
            macro[m] = round(float(np.mean(vals)), 5)
        else:
            macro[m] = 0.0

    return {
        "per_domain": per_domain,
        "macro": macro,
    }


def write_trec_run(
    path: Path | str,
    run: Dict[str, Union[List[Tuple[str, float]], List[str]]],
    run_id: str = "reteco_a2",
    top_k: int = 100,
) -> None:
    """
    Write standard 6-column TREC run format:
      query_id Q0 document_id rank score run_id
    Deduplicates document IDs and limits output to top_k per query.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    with open(p, "w", encoding="utf-8") as f:
        for qid in sorted(run.keys()):
            items = run[qid]
            seen = set()
            rank = 1
            for item in items:
                if isinstance(item, tuple) or isinstance(item, list):
                    doc_id, score = str(item[0]), float(item[1])
                else:
                    doc_id, score = str(item), float(1000 - rank)

                if doc_id in seen:
                    continue
                seen.add(doc_id)
                f.write(f"{qid}\tQ0\t{doc_id}\t{rank}\t{score:.6f}\t{run_id}\n")
                rank += 1
                if rank > top_k:
                    break


def read_trec_run(path: Path | str) -> Dict[str, List[Tuple[str, float]]]:
    """Read a 6-column TREC run file -> {qid: [(doc_id, score), ...]} ordered by rank."""
    run: Dict[str, List[Tuple[int, str, float]]] = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            qid, _, docid, rank, score, _ = parts
            run[qid].append((int(rank), docid, float(score)))

    # Sort each query list by rank ascending
    return {
        qid: [(docid, score) for _, docid, score in sorted(rows, key=lambda x: x[0])]
        for qid, rows in run.items()
    }


def validate_run_file(
    path: Path | str,
    expected_qids: Union[Set[str], List[str]] = None,
    valid_doc_ids: Set[str] = None,
) -> Dict[str, Any]:
    """
    Validate a TREC run file:
      - Strictly 6 columns per row
      - No duplicate document IDs per query
      - Every expected query ID is present
      - Flags unknown document IDs not in corpus (if valid_doc_ids provided)
      - Verifies rank numbering starts at 1 and does not exceed 100

    Returns
    -------
    {
      "is_valid": bool,
      "errors": List[str],
      "warnings": List[str],
      "num_queries": int,
      "num_rows": int
    }
    """
    p = Path(path)
    if not p.exists():
        return {
            "is_valid": False,
            "errors": [f"File not found: {p}"],
            "warnings": [],
            "num_queries": 0,
            "num_rows": 0,
        }

    errors = []
    warnings = []
    queries_found: Set[str] = set()
    query_docs_seen: Dict[str, Set[str]] = defaultdict(set)
    num_rows = 0

    with open(p, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line_str = line.strip()
            if not line_str:
                continue
            num_rows += 1
            parts = line_str.split()
            if len(parts) != 6:
                errors.append(f"Line {line_no}: Expected 6 columns, got {len(parts)} ('{line_str[:50]}...')")
                continue

            qid, q0, docid, rank_str, score_str, run_id = parts
            if q0 != "Q0":
                warnings.append(f"Line {line_no}: Column 2 is '{q0}' (expected 'Q0')")

            try:
                rank = int(rank_str)
                if rank < 1:
                    errors.append(f"Line {line_no}: Rank must be >= 1, got {rank}")
                if rank > 100:
                    warnings.append(f"Line {line_no}: Rank {rank} exceeds top-100 cutoff")
            except ValueError:
                errors.append(f"Line {line_no}: Non-integer rank '{rank_str}'")

            try:
                _ = float(score_str)
            except ValueError:
                errors.append(f"Line {line_no}: Non-numeric score '{score_str}'")

            queries_found.add(qid)
            if docid in query_docs_seen[qid]:
                errors.append(f"Line {line_no}: Duplicate document ID '{docid}' for query '{qid}'")
            else:
                query_docs_seen[qid].add(docid)

            if valid_doc_ids is not None and docid not in valid_doc_ids:
                warnings.append(f"Line {line_no}: Unknown docid '{docid}' not present in valid corpus")

    # Check expected queries
    if expected_qids is not None:
        expected_set = set(expected_qids)
        missing_qids = expected_set - queries_found
        if missing_qids:
            errors.append(f"Missing {len(missing_qids)} expected queries: {sorted(list(missing_qids))[:5]}...")

    is_valid = len(errors) == 0
    return {
        "is_valid": is_valid,
        "errors": errors,
        "warnings": warnings,
        "num_queries": len(queries_found),
        "num_rows": num_rows,
    }
