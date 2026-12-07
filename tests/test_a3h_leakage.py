"""Leakage guards: no dev query id in any training frame, CV fold, reference run or fitted statistic."""
import pandas as pd
import pytest

from src.a3 import cv_corrected as cv
from src.a3.core import DATA, PROC_A2
from src.a2.features_a2 import FEATURE_COLUMNS

needs_data = pytest.mark.skipif(
    not (DATA / "quant" / "examples_dev.jsonl").exists() or not (PROC_A2 / "features_dev.parquet").exists(),
    reason="RETECO data / regenerated A2 features not present")


@needs_data
def test_dev_and_train_query_ids_are_disjoint():
    assert not set(cv.official_qids("train")["query_id"]) & cv.dev_qid_set()
    assert len(cv.dev_qid_set()) == 32


@needs_data
def test_no_dev_qid_in_folds_train_pool_or_reference_runs():
    dev = cv.dev_qid_set()
    assert not set(cv.load_folds()["query_id"]) & dev
    assert not set(cv.load_pool("train")["query_id"]) & dev
    for name in cv.REFERENCE_RUNS:
        assert not set(cv.load_reference_run(name)) & dev, name


@needs_data
def test_assert_train_only_raises_on_dev_rows():
    dev_q = sorted(cv.dev_qid_set())[0]
    with pytest.raises(cv.LeakageError):
        cv.assert_train_only(pd.DataFrame({"query_id": ["x", dev_q]}))


def test_assert_fit_scope_raises_outside_training_folds():
    cv.assert_fit_scope(pd.DataFrame({"query_id": ["a", "b"]}), {"a", "b", "c"})
    with pytest.raises(cv.LeakageError):
        cv.assert_fit_scope(pd.DataFrame({"query_id": ["a", "z"]}), {"a", "b"})


@needs_data
def test_cv_refuses_a_pool_containing_dev_queries():
    train = cv.load_pool("train")
    dev = pd.read_parquet(PROC_A2 / "features_dev.parquet")
    dev["query_id"] = dev["query_id"].astype(str)
    with pytest.raises(cv.LeakageError):
        cv.cv_pool_system(lambda: cv.LambdaRankSystem(FEATURE_COLUMNS, n_estimators=2),
                          pd.concat([train, dev.head(50)], ignore_index=True))


@needs_data
def test_every_fit_only_sees_training_fold_queries(monkeypatch):
    """Spy on fit(): the rows it receives never include the held-out fold or any dev query."""
    folds = cv.load_folds()
    seen = []

    class Spy(cv.LambdaRankSystem):
        def fit(self, train_rows, seed, fold):
            seen.append((fold, set(train_rows["query_id"])))
            return super().fit(train_rows, seed, fold)

    cv.cv_pool_system(lambda: Spy(FEATURE_COLUMNS, n_estimators=2, num_leaves=3), cv.load_pool("train"))
    assert len(seen) == 5
    dev = cv.dev_qid_set()
    for k, qids in seen:
        held_out = set(folds[folds["fold"] == k]["query_id"])
        assert not qids & held_out
        assert not qids & dev
