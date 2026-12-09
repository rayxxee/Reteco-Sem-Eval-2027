"""Selection rule (DEVIATIONS CP2-1), cross-encoder feature attachment and C5, with synthetic CE scores."""
import numpy as np
import pandas as pd
import pytest

from src.a3 import candidates as C
from src.a3 import cv_corrected as cv
from src.a3 import selection as S
from src.a3.core import PROC_A2

needs_data = pytest.mark.skipif(not (PROC_A2 / "features_train.parquet").exists(),
                                reason="regenerated A2 features not present")


def _diff(d_per_domain, n=20, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame([{"domain": dom, "d": d + noise * rng.standard_normal()}
                         for dom, d in d_per_domain.items() for _ in range(n)])


def test_bootstrap_zero_difference_includes_zero():
    b = S.paired_bootstrap(_diff({"law": 0, "quant": 0, "workplace": 0}, noise=0.05), n=2000)
    assert b["includes_0"]


def test_bootstrap_constant_shift_is_exact_and_macro_weighted():
    b = S.paired_bootstrap(_diff({"law": 0.03, "quant": 0.03, "workplace": 0.03}), n=500)
    assert b["ci_lo"] == pytest.approx(0.03) and b["ci_hi"] == pytest.approx(0.03) and not b["includes_0"]
    unequal = pd.concat([_diff({"law": 0.3}, n=2), _diff({"quant": 0.0}, n=50), _diff({"workplace": 0.0}, n=50)])
    b = S.paired_bootstrap(unequal, n=200)
    assert b["delta_macro"] == pytest.approx(0.1)          # domain-macro, not query mean
    assert b["delta_query_mean"] == pytest.approx(0.6 / 102)


def _pq(values):
    rows = []
    for cand, v in values.items():
        for i, x in enumerate(v):
            rows.append({"candidate": cand, "query_id": str(i), "domain": ["law", "quant", "workplace"][i % 3], "ndcg10": x})
    return pd.DataFrame(rows)


def test_select_picks_simplest_not_clearly_beaten():
    rng = np.random.default_rng(1)
    base = rng.uniform(0, 1, 60)
    pq = _pq({"C1": base, "C3": base + rng.normal(0, 0.05, 60), "C2": base + 0.2})
    table = pd.DataFrame({"candidate": ["C1", "C3", "C2"], "cv_seedavg": [0.2, 0.21, 0.4]})
    leader, chosen, steps = S.select(table, pq)
    assert leader == "C2" and chosen == "C2"                   # C2 clearly beats C1 and C3
    pq2 = _pq({"C1": base + 0.2, "C3": base, "C2": base + 0.2 + rng.normal(0, 0.01, 60)})
    leader, chosen, steps = S.select(pd.DataFrame({"candidate": ["C1", "C3", "C2"], "cv_seedavg": [0.39, 0.2, 0.4]}), pq2)
    assert leader == "C2" and chosen == "C1"                   # tie with the simplest -> simplest
    assert [s["simpler"] for s in steps] == ["C1"]             # stops at the first tie


def test_simplicity_order_is_the_registered_one():
    assert S.ORDER == ["C1", "C3", "C2", "C5", "C4"]


def test_freeze_refused_without_all_candidates(monkeypatch):
    monkeypatch.setattr(S, "candidate_configs", lambda: {"C1": {}})
    with pytest.raises(SystemExit, match="refusing to freeze"):
        S.main(["--freeze"])


def _fake_scores(pool, seed=0):
    rng = np.random.default_rng(seed)
    s = pool[["domain", "query_id", "doc_id"]].copy().assign(split="train")
    s["ce_minilm"] = pool["dense_score"].to_numpy() * 3 + rng.normal(0, 0.5, len(pool))
    s["ce_bge"] = rng.normal(0, 1, len(pool))
    return s


@needs_data
def test_ce_features_are_query_local_and_complete():
    pool = cv.load_pool("train")
    scores = _fake_scores(pool)
    full = C.attach_ce(pool, "train", scores)
    q = sorted(pool["query_id"].unique())[:5]
    sub = C.attach_ce(pool[pool["query_id"].isin(q)], "train", scores)
    cols = C.ce_cols(C.CE_MODELS)
    a = full[full["query_id"].isin(q)].sort_values(["query_id", "doc_id"])[cols].to_numpy()
    b = sub.sort_values(["query_id", "doc_id"])[cols].to_numpy()
    np.testing.assert_allclose(a, b)                           # no cross-query statistics
    assert not full[cols].isna().any().any()
    with pytest.raises(ValueError, match="missing"):
        C.attach_ce(pool, "train", scores.iloc[:-1])


@needs_data
def test_c5_alpha_one_is_dense_and_c4_runs():
    pool = cv.load_pool("train")
    pce = C.attach_ce(pool, "train", _fake_scores(pool))
    folds = cv.load_folds()
    r = C.score_predictions(C.c5_predictions(pce, folds, "bge", 1.0), folds, col="mix")
    assert r.stats["mean"] == pytest.approx(cv.cv_reference("dense256").stats["mean"], abs=1e-9)
    feats = C.FEATURE_COLUMNS + C.ce_cols(["minilm"])
    p = C.fold_predictions_feats({"n_estimators": 5, "num_leaves": 7, "max_negatives": 25}, feats, pce, folds, 42)
    assert sum(len(v) for v in p.values()) == len(pce)


def test_report_tables_per_domain_average_to_headline():
    """The committed CV and selection tables obey P0-21 (when present)."""
    from src.a3.core import ROOT
    for path, head in ((ROOT / "outputs/a3/cv/cv_summary.csv", "cv_mean"),
                       (ROOT / "outputs/a3/selection/selection_table.csv", "cv_seedavg")):
        if not path.exists():
            continue
        t = pd.read_csv(path)
        pre = "cv_" if head == "cv_mean" else "q_"
        dom = t[[f"{pre}quant", f"{pre}law", f"{pre}workplace"]].mean(axis=1)
        np.testing.assert_allclose(dom, t[head], atol=1e-9)
