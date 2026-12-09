"""Corrected train-CV (A3_HYBRID_PLAN.md §2.7): no-gold queries kept at 0, folds, determinism, anchor."""
import pandas as pd
import pytest

from src.a3 import cv_corrected as cv
from src.a3.core import DATA, PROC_A2
from src.a2.features_a2 import FEATURE_COLUMNS

needs_data = pytest.mark.skipif(
    not (DATA / "quant" / "qrels_train.txt").exists() or not (PROC_A2 / "features_train.parquet").exists(),
    reason="RETECO data / regenerated A2 features not present (see outputs/a3/phase0/AUDIT.md)")


@pytest.fixture(scope="module")
def pool():
    return cv.load_pool("train")


@needs_data
def test_query_with_no_gold_in_run_scores_zero_and_is_not_dropped():
    folds = cv.load_folds()
    fr = folds[folds["fold"] == 0]
    q0 = fr.iloc[0]["query_id"]
    run = {q0: [("not-a-gold-doc", 1.0)]}            # every other fold query absent from the run
    pq = cv.score_fold(run, fr)
    assert len(pq) == len(fr)                        # nothing dropped
    assert (pq["ndcg10"] == 0).all()


@needs_data
def test_pool_cv_keeps_queries_without_gold_in_pool(pool):
    no_gold = set(pool.groupby("query_id")["label"].max().loc[lambda s: s == 0].index)
    assert len(no_gold) == 12                         # Phase 0: 12/73 train queries
    r = cv.cv_pool_system(lambda: cv.LambdaRankSystem(FEATURE_COLUMNS, n_estimators=5, num_leaves=7),
                          pool, seed=42)
    assert len(r.per_query) == 73
    held = r.per_query.set_index("query_id")
    assert (held.loc[sorted(no_gold), "ndcg10"] == 0).all()


@needs_data
def test_fold_file_matches_official_train_and_a2_construction():
    folds = cv.load_folds()
    official = cv.official_qids("train")
    assert len(folds) == 73 and folds["query_id"].is_unique
    assert set(folds["query_id"]) == set(official["query_id"])
    assert not set(folds["query_id"]) & cv.dev_qid_set()
    assert (folds.groupby("fold")["domain"].nunique() == 3).all()   # every fold has every domain
    rebuilt = cv.make_folds(write=False)
    pd.testing.assert_frame_equal(folds.reset_index(drop=True), rebuilt.reset_index(drop=True))


@needs_data
def test_same_seed_gives_identical_cv_numbers(pool):
    make = lambda: cv.LambdaRankSystem(FEATURE_COLUMNS, n_estimators=10, num_leaves=7)  # noqa: E731
    a = cv.cv_pool_system(make, pool, seed=42)
    b = cv.cv_pool_system(make, pool, seed=42)
    assert a.fold_macro == b.fold_macro
    pd.testing.assert_frame_equal(a.per_query, b.per_query)


@needs_data
def test_dense256_corrected_cv_regression_anchor():
    r = cv.cv_reference("dense256")
    assert r.stats["mean"] == pytest.approx(0.22609, abs=1e-5)   # Phase 0 cv_qrels_diagnostic.json
    assert len(r.per_query) == 73


@needs_data
def test_pool_dense_ranking_equals_dense_run_at_10(pool):
    """Ranking the union pool by dense_score gives the same nDCG@10 as the saved dense run."""
    from src.a2.rerank_a2 import evaluate_predictions_to_run
    run = evaluate_predictions_to_run(pool, pool["dense_score"].to_numpy(), top_k=100)
    a = cv.cv_reference("dense256", run=run)
    b = cv.cv_reference("dense256")
    assert a.fold_macro == pytest.approx(b.fold_macro, abs=1e-9)


@needs_data
def test_per_domain_cv_columns_average_to_headline(pool):
    """P0-21: per-domain CV = mean over folds of within-fold domain means; they average to the headline."""
    import numpy as np
    from src.a3.selection import per_domain_cv
    for r in (cv.cv_reference("dense256"),
              cv.cv_pool_system(lambda: cv.LambdaRankSystem(FEATURE_COLUMNS, n_estimators=10, num_leaves=7), pool, seed=42)):
        dom = {d: np.mean([f[d] for f in r.fold_per_domain]) for d in r.fold_per_domain[0]}
        assert np.mean(list(dom.values())) == pytest.approx(r.stats["mean"], abs=1e-9)
        pd_dom = per_domain_cv(r.per_query)
        assert np.mean(list(pd_dom.values())) == pytest.approx(r.stats["mean"], abs=1e-9)
        for d in dom:
            assert pd_dom[d] == pytest.approx(dom[d], abs=1e-12)


@needs_data
def test_dense256_canonical_headline_and_s5():
    assert cv.cv_reference("dense256").stats["mean"] == pytest.approx(0.22609, abs=1e-5)
