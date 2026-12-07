"""
src/a3/candidates.py
Pre-registered candidate systems C1-C3 (A3_HYBRID_PLAN.md §3) and their corrected-CV grids.

  C1 = S5        LambdaRank on the A2 union pool, 27 features.
                 grid: n_estimators {50,100,200} x num_leaves {7,15,31} x negatives/query {25,50,all}
  C2 = A9-init   C1 with init_score = lambda * dense_score_norm (query-level min-max of the dense
                 score inside the pool, already a feature of the A2 matrix), so the trees learn a
                 correction to dense.   grid: lambda {0.5,1,2,5} x the C1 grid
  C3 = A9-interp score = alpha * norm_dense + (1-alpha) * norm_S5, both min-max normalised within
                 the query. grid: alpha {0,0.1,...,1.0} x the C1 grid (alpha=1 is dense).

Also: the A2 grid (n_est {50,100,200,400} x leaves {7,15,31}, A2 settings) scored BOTH the old
way (pool-only qrels, query mean, queries without in-pool gold dropped; = rerank_a2.run_proposed_cv)
and the corrected way, for the old-vs-corrected table.

Everything here is train-only: it reads the train feature matrix and the frozen folds.
"""
from __future__ import annotations

import itertools
import json
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.a2.eval_utils import evaluate_run_per_query
from src.a2.features_a2 import FEATURE_COLUMNS
from src.a2.rerank_a2 import evaluate_predictions_to_run
from src.a3 import cv_corrected as cv
from src.a3 import metrics
from src.a3.core import N_FOLDS, fold_stats

A2_FIXED = dict(learning_rate=0.05, min_child_samples=5, subsample=0.8, colsample_bytree=0.8)

C1_GRID = [dict(n_estimators=n, num_leaves=l, max_negatives=m)
           for n, l, m in itertools.product([50, 100, 200], [7, 15, 31], [25, 50, None])]
C2_LAMBDAS = [0.5, 1.0, 2.0, 5.0]
C3_ALPHAS = [round(a / 10, 1) for a in range(11)]
A2_GRID = [dict(n_estimators=n, num_leaves=l, max_negatives=50)
           for n, l in itertools.product([50, 100, 200, 400], [7, 15, 31])]


def qnorm(df: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    """Min-max normalise scores within each query (query-local; nothing is fitted)."""
    s = pd.Series(np.asarray(scores, dtype=float), index=df.index)
    g = s.groupby(df["query_id"])
    lo, hi = g.transform("min"), g.transform("max")
    rng = (hi - lo).where((hi - lo) > 1e-12, 1.0)
    return ((s - lo) / rng).to_numpy()


def _system(cfg: dict, init_scale: float = 0.0) -> cv.LambdaRankSystem:
    return cv.LambdaRankSystem(FEATURE_COLUMNS, n_estimators=cfg["n_estimators"], num_leaves=cfg["num_leaves"],
                               max_negatives=cfg["max_negatives"], init_col="dense_score_norm" if init_scale else None,
                               init_scale=init_scale, **A2_FIXED)


def fold_predictions(cfg: dict, pool: pd.DataFrame, folds: pd.DataFrame, seed: int,
                     init_scale: float = 0.0) -> Dict[int, pd.DataFrame]:
    """Held-out predictions per fold for one config: {fold: val_rows with column 'pred'}."""
    out = {}
    for k in range(N_FOLDS):
        tr_q = set(folds[folds["fold"] != k]["query_id"])
        va_q = set(folds[folds["fold"] == k]["query_id"])
        tr = pool[pool["query_id"].isin(tr_q)]
        va = pool[pool["query_id"].isin(va_q)].copy()
        cv.assert_fit_scope(tr, tr_q, what=f"fold {k} training frame")
        m = _system(cfg, init_scale).fit(tr, seed=seed, fold=k)
        va["pred"] = m.predict(va)
        out[k] = va
    return out


def score_predictions(preds: Dict[int, pd.DataFrame], folds: pd.DataFrame, col: str = "pred",
                      name: str = "", meta: Optional[dict] = None) -> cv.CVResult:
    parts = []
    for k, va in preds.items():
        run = evaluate_predictions_to_run(va, va[col].to_numpy(), top_k=100)
        parts.append(cv.score_fold(run, folds[folds["fold"] == k]).assign(fold=k))
    return cv._collect(name, parts, meta or {})


def old_a2_score(preds: Dict[int, pd.DataFrame], pool: pd.DataFrame, col: str = "pred") -> List[float]:
    """The A2 CV scoring (rerank_a2.run_proposed_cv): pool-only qrels, query mean, no-gold queries dropped."""
    pool_qrels = {}
    for _, r in pool[pool["label"] > 0].iterrows():
        pool_qrels.setdefault(str(r["query_id"]), {})[str(r["doc_id"])] = 1
    out = []
    for k, va in preds.items():
        run = evaluate_predictions_to_run(va, va[col].to_numpy(), top_k=100)
        vq = set(va["query_id"])
        ev = evaluate_run_per_query(run, {q: pool_qrels[q] for q in vq if q in pool_qrels})
        out.append(float(np.mean([v["ndcg_cut_10"] for v in ev.values()])))
    return out


def _row(cfg: dict, res: cv.CVResult, **extra) -> dict:
    return {**{k: ("all" if v is None and k == "max_negatives" else v) for k, v in cfg.items()}, **extra,
            "cv_mean": res.stats["mean"], "cv_sd": res.stats["sd"], "cv_se": res.stats["se"],
            "folds": json.dumps([round(x, 5) for x in res.fold_macro]),
            **{f"cv_{d}": float(np.mean([f[d] for f in res.fold_per_domain])) for d in res.fold_per_domain[0]}}


# ── grids ────────────────────────────────────────────────────────────────────
def run_a2_grid(pool, folds, seed=42, log=print) -> pd.DataFrame:
    rows = []
    for cfg in A2_GRID:
        p = fold_predictions(cfg, pool, folds, seed)
        res = score_predictions(p, folds)
        old = old_a2_score(p, pool)
        rows.append(_row(cfg, res, old_cv_mean=float(np.mean(old)), old_cv_sd_ddof0=float(np.std(old))))
        log(f"A2 grid {cfg}: old={np.mean(old):.5f} corrected={res.stats['mean']:.5f}")
    return pd.DataFrame(rows)


def run_c1(pool, folds, seed=42, log=print, keep_preds=False):
    rows, preds = [], {}
    for i, cfg in enumerate(C1_GRID):
        p = fold_predictions(cfg, pool, folds, seed)
        res = score_predictions(p, folds)
        rows.append(_row(cfg, res, candidate="C1"))
        if keep_preds:
            preds[i] = p
        log(f"C1 {cfg}: {res.stats['mean']:.5f} (SE {res.stats['se']:.5f})")
    return pd.DataFrame(rows), preds


def run_c2(pool, folds, seed=42, log=print) -> pd.DataFrame:
    rows = []
    for lam in C2_LAMBDAS:
        for cfg in C1_GRID:
            p = fold_predictions(cfg, pool, folds, seed, init_scale=lam)
            res = score_predictions(p, folds)
            rows.append(_row(cfg, res, candidate="C2", init_lambda=lam))
            log(f"C2 lambda={lam} {cfg}: {res.stats['mean']:.5f}")
    return pd.DataFrame(rows)


def run_c3(c1_preds: Dict[int, Dict[int, pd.DataFrame]], folds, log=print) -> pd.DataFrame:
    rows = []
    for i, cfg in enumerate(C1_GRID):
        for a in C3_ALPHAS:
            mixed = {}
            for k, va in c1_preds[i].items():
                va = va.copy()
                va["mix"] = a * va["dense_score_norm"].to_numpy() + (1 - a) * qnorm(va, va["pred"].to_numpy())
                mixed[k] = va
            res = score_predictions(mixed, folds, col="mix")
            rows.append(_row(cfg, res, candidate="C3", alpha=a))
        log(f"C3 {cfg}: best alpha so far for this config done")
    return pd.DataFrame(rows)


def best_per_domain_table(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values("cv_mean", ascending=False).head(1)


# ── C3 helper, C4 / C5 (cross-encoder; need data/processed/a3h/ce/ce_scores.parquet) ─────────
def mix(va: pd.DataFrame, a: float, other: np.ndarray) -> np.ndarray:
    """alpha * dense_score_norm + (1 - alpha) * query-min-max(other)."""
    return a * va["dense_score_norm"].to_numpy() + (1 - a) * qnorm(va, other)


CE_MODELS = ["minilm", "bge"]
C4_SETS = {"minilm": ["minilm"], "bge": ["bge"], "both": ["minilm", "bge"]}
C5_ALPHAS = C3_ALPHAS


def ce_cols(models) -> List[str]:
    return [f"ce_{m}{s}" for m in models for s in ("", "_norm", "_z", "_rank")]


def attach_ce(pool: pd.DataFrame, split: str, scores: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Add query-local cross-encoder features (raw logit, min-max, z, rank/pool size). Nothing is fitted."""
    if scores is None:
        from src.a3.ce_inputs import verify
        scores = verify()
    s = scores[scores["split"] == split][["domain", "query_id", "doc_id", *[f"ce_{m}" for m in CE_MODELS]]]
    out = pool.merge(s, on=["domain", "query_id", "doc_id"], how="left", validate="one_to_one")
    for m in CE_MODELS:
        c = f"ce_{m}"
        if out[c].isna().any():
            raise ValueError(f"{c} missing for {int(out[c].isna().sum())} pool rows")
        g = out.groupby("query_id")[c]
        out[c + "_norm"] = qnorm(out, out[c].to_numpy())
        out[c + "_z"] = ((out[c] - g.transform("mean")) / g.transform("std").replace(0, 1).fillna(1)).to_numpy()
        out[c + "_rank"] = (g.rank(ascending=False, method="first") / g.transform("size")).to_numpy()
    return out


def _system_feats(cfg: dict, features: List[str]) -> cv.LambdaRankSystem:
    return cv.LambdaRankSystem(features, n_estimators=cfg["n_estimators"], num_leaves=cfg["num_leaves"],
                               max_negatives=cfg["max_negatives"], **A2_FIXED)


def fold_predictions_feats(cfg, features, pool, folds, seed) -> Dict[int, pd.DataFrame]:
    out = {}
    for k in range(N_FOLDS):
        tr_q = set(folds[folds["fold"] != k]["query_id"])
        va_q = set(folds[folds["fold"] == k]["query_id"])
        tr = pool[pool["query_id"].isin(tr_q)]
        va = pool[pool["query_id"].isin(va_q)].copy()
        cv.assert_fit_scope(tr, tr_q, what=f"fold {k} training frame")
        va["pred"] = _system_feats(cfg, features).fit(tr, seed=seed, fold=k).predict(va)
        out[k] = va
    return out


def run_c4(pool_ce, folds, seed=42, log=print) -> pd.DataFrame:
    rows = []
    for set_name, models in C4_SETS.items():
        feats = FEATURE_COLUMNS + ce_cols(models)
        for cfg in C1_GRID:
            res = score_predictions(fold_predictions_feats(cfg, feats, pool_ce, folds, seed), folds)
            rows.append(_row(cfg, res, candidate="C4", ce_set=set_name))
            log(f"C4 {set_name} {cfg}: {res.stats['mean']:.5f}")
    return pd.DataFrame(rows)


def c5_predictions(pool_ce, folds, model: str, alpha: float) -> Dict[int, pd.DataFrame]:
    """C5: alpha * norm(dense) + (1-alpha) * norm(CE) on the union pool. No training, no seed."""
    out = {}
    for k in range(N_FOLDS):
        va = pool_ce[pool_ce["query_id"].isin(set(folds[folds["fold"] == k]["query_id"]))].copy()
        va["mix"] = mix(va, alpha, va[f"ce_{model}"].to_numpy())
        out[k] = va
    return out


def run_c5(pool_ce, folds, log=print) -> pd.DataFrame:
    rows = []
    for m in CE_MODELS:
        for a in C5_ALPHAS:
            res = score_predictions(c5_predictions(pool_ce, folds, m, a), folds, col="mix")
            rows.append({**_row({}, res, candidate="C5", ce_model=m, alpha=a)})
        log(f"C5 {m}: done")
    return pd.DataFrame(rows)
