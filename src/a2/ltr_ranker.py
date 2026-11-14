"""
src/a2/ltr_ranker.py
Supervised Learning-to-Rank using LightGBM LambdaMART.
Enforces query-level grouping and query-level GroupKFold on train queries (Rule 3).
"""
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

from .evaluate_a2 import evaluate_retrieval_run


class LambdaMARTRanker:
    """
    LightGBM LambdaRank implementation for query-grouped ranking.
    """

    def __init__(
        self,
        n_estimators: int = 150,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
        max_depth: int = 4,
        min_child_samples: int = 5,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        seed: int = 42,
    ):
        self.params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [10],
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "min_child_samples": min_child_samples,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": seed,
            "n_jobs": 4,
            "verbosity": -1,
        }
        self.model: lgb.LGBMRanker | None = None
        self.feature_names: List[str] = []

    def fit_with_cv(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        groups_train: List[int],
        train_pairs: List[Tuple[str, str]],
        qrels_train: Dict[str, set[str]],
        feature_names: List[str],
        n_folds: int = 4,
    ) -> Dict[str, Any]:
        """
        Perform GroupKFold cross-validation on train queries, then fit final model on all train data.
        """
        self.feature_names = feature_names
        
        # Build query array per row for grouping
        query_ids = []
        for qid, _ in train_pairs:
            query_ids.append(qid)
        query_ids = np.array(query_ids)
        unique_queries = np.unique(query_ids)

        fold_ndcgs = []
        n_splits = min(n_folds, len(unique_queries))

        if n_splits > 1:
            gkf = GroupKFold(n_splits=n_splits)
            for fold, (trn_idx, val_idx) in enumerate(gkf.split(X_train, y_train, groups=query_ids)):
                # Prepare fold train groups
                trn_qids = query_ids[trn_idx]
                _, trn_group_counts = np.unique(trn_qids, return_counts=True)
                # Keep original query order in group
                trn_unique_ordered = []
                seen = set()
                for q in trn_qids:
                    if q not in seen:
                        seen.add(q)
                        trn_unique_ordered.append(q)
                trn_groups = [np.sum(trn_qids == q) for q in trn_unique_ordered]

                val_qids = query_ids[val_idx]
                val_unique_ordered = []
                seen = set()
                for q in val_qids:
                    if q not in seen:
                        seen.add(q)
                        val_unique_ordered.append(q)
                val_groups = [np.sum(val_qids == q) for q in val_unique_ordered]

                # Fit fold ranker
                fold_model = lgb.LGBMRanker(**self.params)
                fold_model.fit(
                    X_train[trn_idx],
                    y_train[trn_idx],
                    group=trn_groups,
                    eval_set=[(X_train[val_idx], y_train[val_idx])],
                    eval_group=[val_groups],
                    callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
                )

                # Evaluate fold on val set
                val_scores = fold_model.predict(X_train[val_idx])
                val_run = {}
                for i, score in zip(val_idx, val_scores):
                    qid, doc_id = train_pairs[i]
                    val_run.setdefault(qid, []).append((doc_id, float(score)))

                # Sort descending
                for qid in val_run:
                    val_run[qid] = sorted(val_run[qid], key=lambda x: -x[1])

                val_metrics = evaluate_retrieval_run(val_run, qrels_train)
                fold_ndcgs.append(val_metrics["ndcg_cut_10"])

        cv_mean_ndcg = float(np.mean(fold_ndcgs)) if fold_ndcgs else 0.0

        # Fit final model on full training set
        self.model = lgb.LGBMRanker(**self.params)
        self.model.fit(X_train, y_train, group=groups_train)

        return {
            "cv_mean_ndcg10": round(cv_mean_ndcg, 5),
            "cv_fold_ndcgs": [round(x, 5) for x in fold_ndcgs],
            "n_folds": n_splits,
        }

    def predict_and_rank(
        self,
        X: np.ndarray,
        pairs: List[Tuple[str, str]],
        temporal_penalty_enabled: bool = False,
        penalty_per_year_gap: float = 0.05,
    ) -> Dict[str, List[Tuple[str, float]]]:
        """
        Score candidate pairs, apply optional temporal decay rescoring, and sort candidates descending.
        """
        if self.model is None:
            raise RuntimeError("Ranker model is not fitted.")

        raw_scores = self.model.predict(X)
        ranked_run: Dict[str, List[Tuple[str, float]]] = {}

        # Locate min_year_gap column index if temporal penalty enabled
        gap_col_idx = self.feature_names.index("min_year_gap") if "min_year_gap" in self.feature_names else -1

        for i, (qid, doc_id) in enumerate(pairs):
            score = float(raw_scores[i])
            if temporal_penalty_enabled and gap_col_idx >= 0:
                gap = float(X[i, gap_col_idx])
                # Subtract small penalty for extreme year discrepancy
                score = score - (penalty_per_year_gap * min(gap, 20.0))

            ranked_run.setdefault(qid, []).append((doc_id, score))

        for qid in ranked_run:
            ranked_run[qid] = sorted(ranked_run[qid], key=lambda x: -x[1])

        return ranked_run

    def get_feature_importances(self) -> Dict[str, float]:
        """Return normalized feature importances (split gain)."""
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        gains = self.model.booster_.feature_importance(importance_type="gain")
        total = sum(gains) if sum(gains) > 0 else 1.0
        norm_gains = [g / total for g in gains]
        return dict(sorted(zip(self.feature_names, norm_gains), key=lambda x: -x[1]))

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump({"model": self.model, "features": self.feature_names}, f)

    def load(self, path: Path | str) -> "LambdaMARTRanker":
        with open(path, "rb") as f:
            data = pickle.load(f)
            self.model = data["model"]
            self.feature_names = data["features"]
        return self
