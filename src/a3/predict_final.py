"""
src/a3/predict_final.py
Scoring step of the frozen Proposed (final) system (selection commit b7e9f0c) as one command:

    score(q, d) = alpha * minmax_q(dense_score) + (1 - alpha) * minmax_q(ce_<model>)

alpha and the cross-encoder model are read from outputs/a3/selection/selection.json (frozen; never changed here).

Input: a candidate-pool file (.parquet or .csv) with one row per (query, document) and the columns
    query_id, doc_id, dense_score, ce_<model>          (e.g. ce_minilm = raw MiniLM cross-encoder logit)
For a new domain, the pool (BM25 top-100 ∪ dense top-100) and the two model scores are produced by the
starter-kit BM25, the bge-small encoder and the Colab cross-encoder notebook (colab/), which need torch/GPU.

    python -m src.a3.predict_final --pool <pool.parquet> --out <run.trec> [--run-id A3_proposed_final]
    python -m src.a3.predict_final --check-dev      # rebuilds the dev run from cached scores; asserts identity
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.a3 import metrics
from src.a3.candidates import qnorm
from src.a3.core import ROOT

SEL = ROOT / "outputs" / "a3" / "selection" / "selection.json"


def frozen_config() -> dict:
    cfg = json.loads(SEL.read_text(encoding="utf-8"))["chosen_config"]
    return {"alpha": float(cfg["alpha"]), "ce_model": cfg["ce_model"]}


def score(pool: pd.DataFrame, cfg: dict | None = None) -> np.ndarray:
    cfg = cfg or frozen_config()
    ce = f"ce_{cfg['ce_model']}"
    missing = {"query_id", "doc_id", "dense_score", ce} - set(pool.columns)
    if missing:
        raise ValueError(f"pool lacks columns {sorted(missing)}")
    pool = pool.reset_index(drop=True)
    a = cfg["alpha"]
    return a * qnorm(pool, pool["dense_score"].to_numpy()) + (1 - a) * qnorm(pool, pool[ce].to_numpy())


def to_run(pool: pd.DataFrame, s: np.ndarray, k: int = 100) -> dict:
    df = pool.reset_index(drop=True).assign(_s=s)
    df = df.sort_values(["query_id", "_s", "doc_id"], ascending=[True, False, False])
    return {str(q): [(str(d), float(v)) for d, v in zip(g.doc_id, g._s)][:k] for q, g in df.groupby("query_id")}


def check_dev() -> None:
    """Rebuild the committed dev run of Proposed (final) from the cached pool and CE scores."""
    from src.a3.dev_eval import load_dev_pool
    dv = load_dev_pool(with_ce=True)
    assert np.allclose(qnorm(dv, dv["dense_score"].to_numpy()), dv["dense_score_norm"].to_numpy(), atol=1e-9), \
        "dense_score_norm is not the per-query min-max of dense_score"
    new = to_run(dv, score(dv))
    ref = metrics.read_trec_run(ROOT / "outputs/a3/dev/runs/proposed_final.trec")
    assert set(new) == set(ref), "query sets differ"
    worst = 0.0
    for q in ref:
        # trec_eval / pytrec_eval order by score, ties by doc id (descending): compare in that order
        tie_order = lambda lst: [d for d, _ in sorted(lst, key=lambda x: (-round(x[1], 9), [-ord(c) for c in x[0]]))]  # noqa: E731
        assert tie_order(new[q])[:10] == tie_order(ref[q])[:10], f"top-10 differs for {q}"
        rs = dict(ref[q])
        worst = max(worst, max(abs(s - rs[d]) for d, s in new[q] if d in rs))
    assert worst < 1e-6, f"scores differ by {worst}"
    print(f"OK: {len(ref)} dev queries; evaluated top-10 identical to outputs/a3/dev/runs/proposed_final.trec "
          f"(max |score diff| {worst:.1e})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--pool")
    ap.add_argument("--out")
    ap.add_argument("--run-id", default="A3_proposed_final")
    ap.add_argument("--check-dev", action="store_true")
    a = ap.parse_args()
    if a.check_dev:
        return check_dev()
    if not (a.pool and a.out):
        ap.error("--pool and --out are required (or use --check-dev)")
    p = Path(a.pool)
    pool = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, dtype={"query_id": str, "doc_id": str})
    run = to_run(pool, score(pool))
    metrics.write_run(a.out, run, run_id=a.run_id)
    print(f"wrote {a.out}: {len(run)} queries, config {frozen_config()}")


if __name__ == "__main__":
    main()
