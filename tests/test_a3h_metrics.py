"""A3 metrics wrapper: hand-computed nDCG@10, missing/no-gold queries, macro vs query-mean, ddof=1."""
import math

import numpy as np
import pandas as pd
import pytest

from src.a3 import metrics
from src.a3.core import fold_stats, seed_stats


def _ndcg(run, qrels):
    pq = metrics.evaluate(run, {"d": qrels})
    return dict(zip(pq["query_id"], pq["ndcg10"]))


def test_hand_computed_ndcg10():
    # gold {d1, d3}; ranking d1, d2, d3 -> DCG = 1 + 1/log2(4); IDCG = 1 + 1/log2(3)
    expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    got = _ndcg({"q": [("d1", 3.0), ("d2", 2.0), ("d3", 1.0)]}, {"q": {"d1", "d3"}})["q"]
    assert got == pytest.approx(expected, abs=1e-5)
    assert expected == pytest.approx(0.91972, abs=1e-5)


def test_gold_outside_top10_and_out_of_pool_count_as_misses():
    run = {"q": [(f"n{i}", 100.0 - i) for i in range(10)] + [("g1", 1.0)]}
    # g1 at rank 11, g2 never retrieved: nDCG@10 = 0, recall@100 = 1/2
    pq = metrics.evaluate(run, {"d": {"q": {"g1", "g2"}}})
    assert pq.loc[0, "ndcg10"] == 0.0
    assert pq.loc[0, "r100"] == pytest.approx(0.5)


def test_no_gold_in_run_scores_zero():
    assert _ndcg({"q": [("x", 1.0), ("y", 0.5)]}, {"q": {"g"}})["q"] == 0.0


def test_query_missing_from_run_scores_zero_and_is_counted():
    pq = metrics.evaluate({"q1": [("g", 1.0)]}, {"d": {"q1": {"g"}, "q2": {"g"}}})
    assert len(pq) == 2
    assert pq.set_index("query_id").loc["q2", "ndcg10"] == 0.0
    assert pq.set_index("query_id").loc["q1", "ndcg10"] == 1.0


def test_macro_is_domain_mean_then_unweighted_mean():
    pq = pd.DataFrame({"query_id": ["a", "b", "c", "d"], "domain": ["x", "x", "x", "y"],
                       "ndcg10": [1.0, 1.0, 1.0, 0.0]})
    assert metrics.macro(pq, ["ndcg10"])["macro"]["ndcg10"] == pytest.approx(0.5)   # (1 + 0) / 2
    assert metrics.query_mean(pq, ["ndcg10"])["ndcg10"] == pytest.approx(0.75)      # 3 / 4


def test_seed_stats_uses_sample_sd():
    v = [0.17220, 0.18956, 0.17487, 0.22397, 0.17685]   # A2 S5 seeds (Phase 0)
    s = seed_stats(v)
    assert s["sd"] == pytest.approx(np.std(v, ddof=1))
    assert s["sd"] == pytest.approx(0.02146, abs=1e-5)
    assert s["caption"] == "sample SD over 5 seeds"
    f = fold_stats(v)
    assert f["se"] == pytest.approx(f["sd"] / math.sqrt(5))
