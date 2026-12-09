"""
src/a3/metrics.py
Thin wrapper over src/a2/eval_utils.py (pytrec_eval) for A3.

* evaluate()   -> per-query DataFrame (every qrels query present; missing from run => 0)
* macro()      -> official domain-macro: mean within domain, then unweighted mean over domains
* query_mean() -> plain mean over queries (reported separately; A2 significance.csv used this)
* write_run()  -> TREC writer + strict validation (unique docs, ranks 1..n, non-increasing scores)
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd

from src.a2 import eval_utils
from src.a2.eval_utils import read_trec_run  # noqa: F401  (re-export)
from src.data_utils import load_qrels
from src.a3.core import DATA, DOMAINS

PT_METRICS = ["ndcg_cut_10", "recall_10", "map_cut_10", "recip_rank", "recall_100"]
COLS = {"ndcg_cut_10": "ndcg10", "recall_10": "r10", "map_cut_10": "map10",
        "recip_rank": "mrr", "recall_100": "r100"}
METRIC_COLS = list(COLS.values())


def load_qrels_split(split: str, domains: Iterable[str] = DOMAINS) -> Dict[str, Dict[str, set]]:
    """{domain: {qid: set(gold doc ids)}} from the official qrels files."""
    return {d: load_qrels(DATA / d, split) for d in domains}


def evaluate(run: Dict[str, List[Tuple[str, float]]],
             qrels_by_domain: Dict[str, Dict[str, set]]) -> pd.DataFrame:
    """Per-query metrics for every query in the qrels (absent from run => all metrics 0)."""
    rows = []
    for dom, qrels in qrels_by_domain.items():
        if not qrels:
            continue
        sub = {q: run.get(q, []) for q in qrels}
        pq = eval_utils.evaluate_run_per_query(sub, qrels, metrics=PT_METRICS)
        for qid, m in pq.items():
            rows.append({"query_id": qid, "domain": dom, **{COLS[k]: m[k] for k in PT_METRICS}})
    return pd.DataFrame(rows, columns=["query_id", "domain"] + METRIC_COLS)


def macro(per_query: pd.DataFrame, cols: Iterable[str] = METRIC_COLS) -> dict:
    """Official aggregation: mean within each domain, then unweighted mean over domains."""
    cols = list(cols)
    dom = per_query.groupby("domain")[cols].mean()
    out = {"macro": {c: float(dom[c].mean()) for c in cols},
           "per_domain": {d: {c: float(dom.loc[d, c]) for c in cols} for d in dom.index}}
    return out


def query_mean(per_query: pd.DataFrame, cols: Iterable[str] = METRIC_COLS) -> dict:
    return {c: float(per_query[c].mean()) for c in cols}


class TrecValidationError(ValueError):
    pass


def validate_trec(path: Path | str, expected_qids: Iterable[str] | None = None) -> dict:
    """Strict check: 6 columns, unique doc per query, ranks exactly 1..n, scores non-increasing."""
    rows = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 6:
                raise TrecValidationError(f"line {i}: expected 6 columns, got {len(parts)}")
            q, _, d, r, s, _ = parts
            rows[q].append((int(r), d, float(s)))
    for q, items in rows.items():
        items.sort()
        ranks = [r for r, _, _ in items]
        if ranks != list(range(1, len(items) + 1)):
            raise TrecValidationError(f"query {q}: ranks are not 1..{len(items)}")
        docs = [d for _, d, _ in items]
        if len(set(docs)) != len(docs):
            raise TrecValidationError(f"query {q}: duplicate document ids")
        scores = [s for _, _, s in items]
        if any(b > a for a, b in zip(scores, scores[1:])):
            raise TrecValidationError(f"query {q}: scores increase with rank (inconsistent with official scorer)")
    if expected_qids is not None:
        extra = set(rows) - set(expected_qids)
        if extra:
            raise TrecValidationError(f"unexpected query ids: {sorted(extra)[:5]}")
    return {"n_queries": len(rows), "n_rows": sum(len(v) for v in rows.values())}


def write_run(path: Path | str, run: Dict[str, List[Tuple[str, float]]], run_id: str,
              k: int = 100, expected_qids: Iterable[str] | None = None) -> dict:
    """Write a 6-column TREC run (top-k, dedup) and validate it; raises on any violation."""
    eval_utils.write_trec_run(path, run, run_id=run_id, top_k=k)
    return validate_trec(path, expected_qids)
