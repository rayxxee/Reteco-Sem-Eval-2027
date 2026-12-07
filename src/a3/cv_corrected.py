"""
src/a3/cv_corrected.py
Corrected grouped train cross-validation (A3_HYBRID_PLAN.md §2; fixes DEVIATIONS P0-10).

Differences from the A2 CV (src/a2/rerank_a2.py:run_proposed_cv):
  1. Held-out folds are scored against the FULL official train qrels. Gold documents
     outside the candidate pool count as misses, and a query with no gold in the pool
     stays in the fold with nDCG = 0 (A2 dropped 12/73 such queries).
  2. Aggregation inside a fold is the official domain-macro (mean within each domain,
     then unweighted mean over domains), not a plain query mean.
  3. No early stopping on the held-out fold: models use a fixed number of trees.
     If early stopping is ever needed, use inner_split() on the training-fold queries only.
  4. Leakage guards run on every fit: no dev query may enter a training frame, and
     anything fitted may only see training-fold queries (assert_fit_scope).
  5. Fold assignment is frozen in data/splits/train_cv_folds.csv and shared by every
     candidate and reference system.

Feature-fitting statistics: the A2 feature matrix (src/a2/features_a2.py) contains only
query-local values (per-query min-max normalisation, ranks, overlaps) and corpus-only
statistics (TF-IDF fitted on corpus text, features_a2.py:301; BM25 idf/avgdl from the
corpus). No feature uses labels or statistics pooled across queries, so the matrix
can be computed once and shared across folds.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from src.a2.eval_utils import read_trec_run
from src.a2.rerank_a2 import (
    downsample_negatives_per_query,
    evaluate_predictions_to_run,
    prepare_lgbm_data,
)
from src.data_utils import load_queries_1a
from src.a3 import metrics
from src.a3.core import DATA, DOMAINS, FOLD_SEED, N_FOLDS, PROC_A2, ROOT, SPLITS, fold_stats, lgb_params

FOLDS_CSV = SPLITS / "train_cv_folds.csv"


class LeakageError(AssertionError):
    pass


# ── query ids ─────────────────────────────────────────────────────────────────
def official_qids(split: str, domains: Iterable[str] = DOMAINS) -> pd.DataFrame:
    rows = [{"query_id": q["id"], "domain": d} for d in domains for q in load_queries_1a(DATA / d, split)]
    return pd.DataFrame(rows)


def dev_qid_set() -> set:
    return set(official_qids("dev")["query_id"])


# ── folds ─────────────────────────────────────────────────────────────────────
def a2_query_order(features_train: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Unique (domain, query_id) in the row order of the A2 train feature matrix (= A2 fold input)."""
    if features_train is None:
        features_train = pd.read_parquet(PROC_A2 / "features_train.parquet", columns=["domain", "query_id"])
    return features_train[["domain", "query_id"]].drop_duplicates().reset_index(drop=True)


def make_folds(write: bool = True) -> pd.DataFrame:
    """Build the frozen 5-fold assignment exactly as A2 did and save it (plus qid lists)."""
    uq = a2_query_order()
    official = official_qids("train")
    if set(uq["query_id"]) != set(official["query_id"]):
        raise ValueError("A2 train feature matrix does not cover exactly the official train queries")
    assert_train_only(uq["query_id"], what="fold construction")
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
    fold = np.empty(len(uq), dtype=int)
    for k, (_, vi) in enumerate(sgkf.split(uq, uq["domain"], groups=uq["query_id"])):
        fold[vi] = k
    folds = uq.assign(fold=fold)[["query_id", "domain", "fold"]]
    if write:
        SPLITS.mkdir(parents=True, exist_ok=True)
        folds.to_csv(FOLDS_CSV, index=False)
        for split in ["train", "dev"]:
            q = official_qids(split)
            for d in DOMAINS:
                ids = sorted(q[q["domain"] == d]["query_id"])
                (SPLITS / f"{split}_qids_{d}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    return folds


def load_folds() -> pd.DataFrame:
    folds = pd.read_csv(FOLDS_CSV, dtype={"query_id": str, "domain": str, "fold": int})
    assert_train_only(folds["query_id"], what="fold file")
    return folds


# ── leakage guards ────────────────────────────────────────────────────────────
def _qids(x) -> set:
    if isinstance(x, pd.DataFrame):
        return set(x["query_id"].astype(str))
    return {str(q) for q in x}


def assert_train_only(x, what: str = "frame") -> None:
    """Raise if any official dev query id appears in x (DataFrame with query_id, or iterable)."""
    bad = _qids(x) & dev_qid_set()
    if bad:
        raise LeakageError(f"dev query ids in {what}: {sorted(bad)[:5]}")


def assert_fit_scope(x, allowed_qids: Iterable[str], what: str = "fit") -> None:
    """Raise if anything being fitted sees a query outside the allowed (training-fold) ids."""
    bad = _qids(x) - {str(q) for q in allowed_qids}
    if bad:
        raise LeakageError(f"{what} sees {len(bad)} query id(s) outside its training folds: {sorted(bad)[:5]}")


def inner_split(train_rows: pd.DataFrame, frac: float = 0.2, seed: int = FOLD_SEED):
    """Grouped inner validation split over TRAINING-fold queries only (for any early stopping)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    ti, vi = next(gss.split(train_rows, groups=train_rows["query_id"]))
    return train_rows.iloc[ti], train_rows.iloc[vi]


# ── scoring ───────────────────────────────────────────────────────────────────
_TRAIN_QRELS: Dict[str, Dict[str, set]] | None = None


def train_qrels() -> Dict[str, Dict[str, set]]:
    global _TRAIN_QRELS
    if _TRAIN_QRELS is None:
        _TRAIN_QRELS = metrics.load_qrels_split("train")
    return _TRAIN_QRELS


def score_fold(run: Dict[str, list], fold_rows: pd.DataFrame) -> pd.DataFrame:
    """Per-query metrics for every query of a held-out fold against the FULL train qrels."""
    tq = train_qrels()
    sub = {d: {q: tq[d][q] for q in fold_rows[fold_rows["domain"] == d]["query_id"]} for d in DOMAINS}
    missing = set(fold_rows["query_id"]) - {q for d in sub for q in sub[d]}
    if missing:
        raise ValueError(f"fold queries without official train qrels: {sorted(missing)[:5]}")
    pq = metrics.evaluate(run, sub)
    assert len(pq) == len(fold_rows), "every fold query must be scored (none dropped)"
    return pq


@dataclass
class CVResult:
    name: str
    per_query: pd.DataFrame                      # query_id, domain, fold, metric cols
    fold_macro: List[float]                      # ndcg10 domain-macro per fold
    fold_per_domain: List[dict]
    stats: dict                                  # mean, sd (ddof=1), se, k
    pooled: dict                                 # domain-macro over all held-out queries
    meta: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {"name": self.name, "cv_ndcg10": self.stats, "fold_ndcg10": self.fold_macro,
                "fold_per_domain_ndcg10": self.fold_per_domain, "pooled_macro": self.pooled, **self.meta}


def _collect(name: str, parts: List[pd.DataFrame], meta: dict) -> CVResult:
    pq = pd.concat(parts, ignore_index=True)
    fm, fpd = [], []
    for k in sorted(pq["fold"].unique()):
        agg = metrics.macro(pq[pq["fold"] == k])
        fm.append(agg["macro"]["ndcg10"])
        fpd.append({d: v["ndcg10"] for d, v in agg["per_domain"].items()})
    pooled = metrics.macro(pq)
    return CVResult(name, pq, fm, fpd, fold_stats(fm), pooled, meta)


# ── systems ───────────────────────────────────────────────────────────────────
REFERENCE_RUNS = {
    # name: (path pattern, provenance label)
    "dense256": ("outputs/runs/dense_{dom}_train.trec", "A1 frozen bge-small-en-v1.5, 256 tokens (saved run)"),
    "bm25": ("outputs/runs/bm25_official_{dom}_train.trec", "starter-kit BM25 k1=0.9 b=0.4 (saved run)"),
    "tfidf": ("outputs/runs/tfidf_{dom}_train.trec", "A1 corpus TF-IDF cosine (saved run)"),
    "dense512": ("outputs/a3/runs/dense512_{dom}_train.run",
                 "Prior-team-A3 (re-scored); not regenerable locally"),
    "bm25_clean": ("outputs/a3/runs/bm25_clean_{dom}_train.run", "Prior-team-A3 (re-scored)"),
}


def load_reference_run(name: str) -> Dict[str, list]:
    pat, _ = REFERENCE_RUNS[name]
    run = {}
    for d in DOMAINS:
        run.update(read_trec_run(ROOT / pat.format(dom=d)))
    assert_train_only(run.keys(), what=f"reference run {name}")
    return run


def cv_reference(name: str, run: Optional[Dict[str, list]] = None, folds: Optional[pd.DataFrame] = None) -> CVResult:
    """A fixed ranking (no fitting) scored on each held-out fold of the shared folds."""
    folds = load_folds() if folds is None else folds
    run = load_reference_run(name) if run is None else run
    parts = []
    for k in range(N_FOLDS):
        fr = folds[folds["fold"] == k]
        parts.append(score_fold(run, fr).assign(fold=k))
    prov = REFERENCE_RUNS.get(name, ("", "custom run"))[1]
    return _collect(name, parts, {"provenance": prov, "kind": "reference"})


class PoolRanker:
    """Interface for a candidate reranker on the pool feature matrix."""
    name = "pool_ranker"

    def fit(self, train_rows: pd.DataFrame, seed: int, fold: int) -> "PoolRanker":
        raise NotImplementedError

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def params(self) -> dict:
        return {}


class LambdaRankSystem(PoolRanker):
    """C1-style LightGBM LambdaRank on a feature list (fixed trees; no early stopping)."""

    def __init__(self, features: List[str], n_estimators=50, num_leaves=31, max_negatives=50,
                 learning_rate=0.05, min_child_samples=5, subsample=0.8, colsample_bytree=0.8,
                 init_col: Optional[str] = None, init_scale: float = 0.0, name: str = "lambdarank"):
        self.features, self.name = list(features), name
        self.hp = dict(n_estimators=n_estimators, num_leaves=num_leaves, learning_rate=learning_rate,
                       min_child_samples=min_child_samples, subsample=subsample, subsample_freq=1,
                       colsample_bytree=colsample_bytree)
        self.max_negatives = max_negatives
        self.init_col, self.init_scale = init_col, init_scale
        self.model = None

    def params(self) -> dict:
        return {**self.hp, "max_negatives": self.max_negatives, "init_col": self.init_col,
                "init_scale": self.init_scale, "n_features": len(self.features)}

    def _init(self, rows):
        if self.init_col and self.init_scale:
            return self.init_scale * rows[self.init_col].to_numpy(dtype=np.float64)
        return None

    def fit(self, train_rows, seed, fold):
        import lightgbm as lgb
        rows = train_rows
        if self.max_negatives is not None:
            rows = downsample_negatives_per_query(train_rows, max_negatives=self.max_negatives, seed=seed + fold)
        X, y, g, srt = prepare_lgbm_data(rows, self.features)
        self.model = lgb.LGBMRanker(objective="lambdarank", **lgb_params(seed, **self.hp))
        kw = {"group": g}
        init = self._init(srt)
        if init is not None:
            kw["init_score"] = init
        self.model.fit(X, y, **kw)
        return self

    def predict(self, rows):
        import warnings
        with warnings.catch_warnings():  # sklearn feature-name notice: X is positional numpy by design
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            raw = self.model.predict(rows[self.features].to_numpy(dtype=np.float32))
        init = self._init(rows)
        return raw + init if init is not None else raw


def cv_pool_system(system_factory: Callable[[], PoolRanker], pool: pd.DataFrame, seed: int = FOLD_SEED,
                   folds: Optional[pd.DataFrame] = None, name: Optional[str] = None) -> CVResult:
    """Fit on 4 folds, rank the held-out fold's pool, score it against the full train qrels."""
    folds = load_folds() if folds is None else folds
    assert_train_only(pool, what="candidate pool")
    parts, params = [], None
    for k in range(N_FOLDS):
        tr_q = set(folds[folds["fold"] != k]["query_id"])
        va_rows = folds[folds["fold"] == k]
        tr = pool[pool["query_id"].isin(tr_q)]
        va = pool[pool["query_id"].isin(set(va_rows["query_id"]))]
        assert_fit_scope(tr, tr_q, what=f"fold {k} training frame")
        sysm = system_factory()
        sysm.fit(tr, seed=seed, fold=k)
        run = evaluate_predictions_to_run(va, sysm.predict(va), top_k=100)
        parts.append(score_fold(run, va_rows).assign(fold=k))
        params = sysm.params()
    return _collect(name or system_factory().name, parts, {"kind": "pool_system", "params": params, "seed": seed})


def grid_cv(make_system: Callable[[dict], PoolRanker], grid: List[dict], pool: pd.DataFrame,
            seed: int = FOLD_SEED, folds: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Run cv_pool_system for every config in `grid`; one row per config (mean, sd, se, per-fold)."""
    folds = load_folds() if folds is None else folds
    rows = []
    for cfg in grid:
        r = cv_pool_system(lambda: make_system(cfg), pool, seed=seed, folds=folds)
        rows.append({**cfg, "cv_mean": r.stats["mean"], "cv_sd": r.stats["sd"], "cv_se": r.stats["se"],
                     "folds": json.dumps([round(x, 5) for x in r.fold_macro]),
                     "pooled_macro": r.pooled["macro"]["ndcg10"]})
    return pd.DataFrame(rows).sort_values("cv_mean", ascending=False).reset_index(drop=True)


def load_pool(split: str = "train") -> pd.DataFrame:
    """The A2 union-pool feature matrix (regenerated in Phase 0; see AUDIT.md)."""
    df = pd.read_parquet(PROC_A2 / f"features_{split}.parquet")
    df["query_id"] = df["query_id"].astype(str)
    if split == "train":
        assert_train_only(df, what="train feature matrix")
    return df


if __name__ == "__main__":
    f = make_folds()
    print(f.groupby(["fold", "domain"]).size().unstack())
    print(f"wrote {FOLDS_CSV.relative_to(ROOT)} and data/splits/*_qids_*.txt")
