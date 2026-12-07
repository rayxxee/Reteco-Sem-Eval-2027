"""Determinism: the same seed gives a byte-identical TREC run file."""
import pytest

from src.a2.features_a2 import FEATURE_COLUMNS
from src.a2.rerank_a2 import evaluate_predictions_to_run
from src.a3 import cv_corrected as cv, metrics
from src.a3.core import PROC_A2

needs_data = pytest.mark.skipif(not (PROC_A2 / "features_train.parquet").exists(),
                                reason="regenerated A2 features not present")


def _run_file(tmp_path, tag, seed):
    pool, folds = cv.load_pool("train"), cv.load_folds()
    tr_q = set(folds[folds["fold"] != 4]["query_id"])
    va_q = set(folds[folds["fold"] == 4]["query_id"])
    tr, va = pool[pool["query_id"].isin(tr_q)], pool[pool["query_id"].isin(va_q)]
    m = cv.LambdaRankSystem(FEATURE_COLUMNS, n_estimators=20, num_leaves=15).fit(tr, seed=seed, fold=4)
    p = tmp_path / f"{tag}.trec"
    metrics.write_run(p, evaluate_predictions_to_run(va, m.predict(va), top_k=100), run_id="det",
                      expected_qids=va_q)
    return p.read_bytes()


@needs_data
def test_same_seed_same_run_file(tmp_path):
    assert _run_file(tmp_path, "a", 42) == _run_file(tmp_path, "b", 42)


@needs_data
def test_different_seed_changes_model(tmp_path):
    # sanity: the seed actually matters (bagging/feature subsampling), so the test above is meaningful
    assert _run_file(tmp_path, "a", 42) != _run_file(tmp_path, "c", 43)
