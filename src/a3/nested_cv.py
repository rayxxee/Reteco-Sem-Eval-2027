"""
src/a3/nested_cv.py
Selection-adjusted (nested) corrected-CV estimates for C1-C5 (train only; does NOT change the selection).

Outer loop: the 5 frozen folds. For outer fold k, the inner CV is leave-one-fold-out over the other 4
folds (grouped and domain-stratified by construction). Each configuration is scored by the mean inner
fold-macro nDCG@10; the best is refit on all 4 training folds and scored on fold k (full train qrels).
Seed 42 only. Grids for C2 and C4 are reduced to keep the run short (DEVIATIONS CP4-1).

    python -m src.a3.nested_cv     -> outputs/a3/selection/nested_cv.csv, nested_cv_choices.csv
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd

from src.a2.features_a2 import FEATURE_COLUMNS
from src.a2.rerank_a2 import evaluate_predictions_to_run
from src.a3 import candidates as C
from src.a3 import cv_corrected as cv
from src.a3.core import N_FOLDS, ROOT, fold_stats

OUT = ROOT / "outputs" / "a3" / "selection"
SEED = 42

C2_GRID = [dict(n_estimators=50, num_leaves=l, max_negatives=m, init_lambda=lam)
           for lam, l, m in itertools.product([1.0, 2.0, 5.0], [7, 15, 31], [25, 50])]
C4_GRID = [dict(n_estimators=n, num_leaves=l, max_negatives=m, ce_set=s)
           for s, n, l, m in itertools.product(["minilm", "both"], [50, 100], [7, 15, 31], [25, 50])]


def fold_macro(rows: pd.DataFrame, scores: np.ndarray, fold_rows: pd.DataFrame) -> float:
    pq = cv.score_fold(evaluate_predictions_to_run(rows, scores, top_k=100), fold_rows)
    return float(pq.groupby("domain")["ndcg10"].mean().mean())


def _fit_predict(kind, cfg, tr, va):
    g = {k: cfg[k] for k in ("n_estimators", "num_leaves", "max_negatives")}
    if kind in ("C1", "C3"):
        m = C._system(g)
    elif kind == "C2":
        m = C._system(g, init_scale=cfg["init_lambda"])
    elif kind == "C4":
        m = C._system_feats(g, FEATURE_COLUMNS + C.ce_cols(C.C4_SETS[cfg["ce_set"]]))
    return m.fit(tr, seed=SEED, fold=0).predict(va)


def nested(kind, grid, pool, folds, log=print):
    """Returns (outer fold scores, chosen configs). For C3 the grid is C1-configs x alpha."""
    outer, chosen = [], []
    for k in range(N_FOLDS):
        inner_folds = [j for j in range(N_FOLDS) if j != k]
        tr_q = set(folds[folds.fold != k].query_id)
        cv.assert_fit_scope(pool[pool.query_id.isin(tr_q)], tr_q, what=f"outer {k}")
        scores = {}
        for j in inner_folds:
            itr = pool[pool.query_id.isin(set(folds[(folds.fold != k) & (folds.fold != j)].query_id))]
            iva = pool[pool.query_id.isin(set(folds[folds.fold == j].query_id))]
            fr = folds[folds.fold == j]
            if kind == "C5":
                for m, a in itertools.product(C.CE_MODELS, C.C5_ALPHAS):
                    scores.setdefault(json.dumps({"ce_model": m, "alpha": a}), []).append(
                        fold_macro(iva, C.mix(iva, a, iva[f"ce_{m}"].to_numpy()), fr))
                continue
            for cfg in grid:
                p = _fit_predict(kind, cfg, itr, iva)
                if kind == "C3":
                    for a in C.C3_ALPHAS:
                        scores.setdefault(json.dumps({**cfg, "alpha": a}), []).append(
                            fold_macro(iva, C.mix(iva, a, p), fr))
                else:
                    scores.setdefault(json.dumps(cfg), []).append(fold_macro(iva, p, fr))
        best_key = max(scores, key=lambda s: np.mean(scores[s]))
        best = json.loads(best_key)
        tr = pool[pool.query_id.isin(tr_q)]
        va = pool[pool.query_id.isin(set(folds[folds.fold == k].query_id))]
        if kind == "C5":
            s = C.mix(va, best["alpha"], va[f"ce_{best['ce_model']}"].to_numpy())
        elif kind == "C3":
            s = C.mix(va, best["alpha"], _fit_predict("C1", best, tr, va))
        else:
            s = _fit_predict(kind, best, tr, va)
        outer.append(fold_macro(va, s, folds[folds.fold == k]))
        chosen.append({"candidate": kind, "outer_fold": k, "config": best_key,
                       "inner_score": float(np.mean(scores[best_key])), "outer_score": outer[-1]})
        log(f"{kind} outer fold {k}: chose {best_key} inner={np.mean(scores[best_key]):.4f} outer={outer[-1]:.4f}")
    return outer, chosen


def main():
    pool = C.attach_ce(cv.load_pool("train"), "train")
    folds = cv.load_folds()
    grids = {"C5": None, "C1": C.C1_GRID, "C3": C.C1_GRID, "C2": C2_GRID, "C4": C4_GRID}
    rows, choices = [], []
    sel = pd.read_csv(OUT / "selection_table.csv").set_index("candidate")
    for kind, grid in grids.items():
        t0 = time.time()
        outer, ch = nested(kind, grid, pool, folds)
        st = fold_stats(outer)
        rows.append({"candidate": kind, "nested_cv": st["mean"], "nested_se": st["se"],
                     "non_nested_seed42": None, "non_nested_seedavg": float(sel.loc[kind, "cv_seedavg"]),
                     "grid_size": (len(C.CE_MODELS) * len(C.C5_ALPHAS) if kind == "C5" else
                                   len(grid) * (len(C.C3_ALPHAS) if kind == "C3" else 1)),
                     "folds": json.dumps([round(x, 5) for x in outer]), "runtime_s": round(time.time() - t0, 1)})
        choices += ch
        pd.DataFrame(rows).to_csv(OUT / "nested_cv.csv", index=False)
        pd.DataFrame(choices).to_csv(OUT / "nested_cv_choices.csv", index=False)
        print(f"== {kind}: nested {st['mean']:.4f} (SE {st['se']:.4f}) in {time.time() - t0:.0f}s", flush=True)
    # seed-42 non-nested best of each candidate's full grid
    best42 = {"C1": pd.read_csv(ROOT / "outputs/a3/cv/cv_c1_c3.csv").cv_mean.max(),
              "C2": pd.read_csv(ROOT / "outputs/a3/cv/cv_c2.csv").cv_mean.max(),
              "C3": pd.read_csv(ROOT / "outputs/a3/cv/cv_c3.csv").cv_mean.max(),
              "C4": pd.read_csv(ROOT / "outputs/a3/cv/cv_c4.csv").cv_mean.max(),
              "C5": pd.read_csv(ROOT / "outputs/a3/cv/cv_c5.csv").cv_mean.max()}
    df = pd.DataFrame(rows)
    df["non_nested_seed42"] = df.candidate.map(best42)
    df.to_csv(OUT / "nested_cv.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
