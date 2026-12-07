"""
src/a3/experiments.py
Single entry point for A3 (hybrid) experiments:

    python -m src.a3.experiments --config configs/a3/hybrid/<exp>.yaml [--force]

The config's `kind` selects the experiment type. Implemented kinds:
  cv_reference : score a fixed reference ranking (saved train run) with the corrected,
                 frozen-fold train CV (src/a3/cv_corrected.py). Train data only.
Kinds for candidate CV (C1-C5), final training and dev evaluation are added at the
checkpoints defined in A3_HYBRID_PLAN.md §5/§9; none of them exists before it is approved.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.a3 import cv_corrected as cv
from src.a3.core import ROOT, load_yaml
from src.a3.run_registry import Run


def run_cv_reference(cfg: dict, force: bool) -> dict:
    name = cfg["reference"]
    with Run(cfg["name"], cfg, seed=None, force=force) as r:
        if r.skip:
            print(f"[skip] {r.run_id} exists (use --force to re-run)")
            return r.load_summary()
        run = cv.load_reference_run(name)
        res = cv.cv_reference(name, run=run)
        r.log(f"reference={name}; folds={[round(x, 5) for x in res.fold_macro]}; "
              f"mean={res.stats['mean']:.5f} sd={res.stats['sd']:.5f} se={res.stats['se']:.5f}")
        r.save_per_query(res.per_query)
        train_q = set(cv.load_folds()["query_id"])
        r.save_run({q: v for q, v in run.items() if q in train_q}, expected_qids=train_q)
        return r.finish(res.summary())


CV_DIR = ROOT / "outputs" / "a3" / "cv"


def _grid_run(cfg: dict, force: bool, body) -> dict:
    """Shared wrapper for train-only CV grids: registry entry + copy of the grid table to outputs/a3/cv/."""
    with Run(cfg["name"], cfg, seed=cfg.get("seed", 42), force=force) as r:
        if r.skip:
            print(f"[skip] {r.run_id} exists (use --force to re-run)")
            return r.load_summary()
        CV_DIR.mkdir(parents=True, exist_ok=True)
        pool, folds = cv.load_pool("train"), cv.load_folds()
        grid, best_pq, extra = body(pool, folds, r)
        grid.to_csv(r.dir / "grid.csv", index=False)
        grid.to_csv(CV_DIR / f"{cfg['name']}.csv", index=False)
        if best_pq is not None:
            r.save_per_query(best_pq)
        best = grid.sort_values("cv_mean", ascending=False).iloc[0].to_dict()
        res = {"cv_ndcg10": {"mean": best["cv_mean"], "sd": best["cv_sd"], "se": best["cv_se"], "k": 5},
               "best_config": best, "n_configs": len(grid), **extra}
        return r.finish(res)


def run_cv_a2_grid(cfg, force):
    from src.a3 import candidates as C

    def body(pool, folds, r):
        g = C.run_a2_grid(pool, folds, seed=cfg.get("seed", 42), log=r.log)
        return g, None, {}
    return _grid_run(cfg, force, body)


def run_cv_c1_c3(cfg, force):
    from src.a3 import candidates as C

    def body(pool, folds, r):
        c1, preds = C.run_c1(pool, folds, seed=cfg.get("seed", 42), log=r.log, keep_preds=True)
        c3 = C.run_c3(preds, folds, log=r.log)
        c3.to_csv(CV_DIR / "cv_c3.csv", index=False)
        c3.to_csv(r.dir / "grid_c3.csv", index=False)
        # per-query held-out scores of the best C1 and best C3 configs (for later paired comparisons)
        i1 = int(c1["cv_mean"].idxmax())
        pq1 = C.score_predictions(preds[i1], folds).per_query.assign(system="C1_best")
        b3 = c3.loc[c3["cv_mean"].idxmax()]
        i3 = next(i for i, g in enumerate(C.C1_GRID)
                  if g["n_estimators"] == b3["n_estimators"] and g["num_leaves"] == b3["num_leaves"]
                  and (g["max_negatives"] or "all") == b3["max_negatives"])
        mixed = {}
        for k, va in preds[i3].items():
            va = va.copy()
            va["mix"] = b3["alpha"] * va["dense_score_norm"].to_numpy() + (1 - b3["alpha"]) * C.qnorm(va, va["pred"].to_numpy())
            mixed[k] = va
        pq3 = C.score_predictions(mixed, folds, col="mix").per_query.assign(system="C3_best")
        best3 = b3.to_dict()
        return c1, pd.concat([pq1, pq3], ignore_index=True), {"c3_best_config": best3}
    return _grid_run(cfg, force, body)


def run_cv_c2(cfg, force):
    from src.a3 import candidates as C

    def body(pool, folds, r):
        g = C.run_c2(pool, folds, seed=cfg.get("seed", 42), log=r.log)
        b = g.loc[g["cv_mean"].idxmax()]
        cfg1 = {"n_estimators": int(b["n_estimators"]), "num_leaves": int(b["num_leaves"]),
                "max_negatives": None if b["max_negatives"] == "all" else int(b["max_negatives"])}
        p = C.fold_predictions(cfg1, pool, folds, cfg.get("seed", 42), init_scale=float(b["init_lambda"]))
        pq = C.score_predictions(p, folds).per_query.assign(system="C2_best")
        return g, pq, {}
    return _grid_run(cfg, force, body)


def run_cv_c4(cfg, force):
    from src.a3 import candidates as C

    def body(pool, folds, r):
        pce = C.attach_ce(pool, "train")
        return C.run_c4(pce, folds, seed=cfg.get("seed", 42), log=r.log), None, {}
    return _grid_run(cfg, force, body)


def run_cv_c5(cfg, force):
    from src.a3 import candidates as C

    def body(pool, folds, r):
        pce = C.attach_ce(pool, "train")
        return C.run_c5(pce, folds, log=r.log), None, {}
    return _grid_run(cfg, force, body)


KINDS = {"cv_reference": run_cv_reference, "cv_a2_grid": run_cv_a2_grid,
         "cv_c1_c3": run_cv_c1_c3, "cv_c2": run_cv_c2, "cv_c4": run_cv_c4, "cv_c5": run_cv_c5}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_yaml(ROOT / a.config if not Path(a.config).is_absolute() else a.config)
    kind = cfg.get("kind")
    if kind not in KINDS:
        sys.exit(f"unknown or not-yet-approved experiment kind: {kind!r}; available: {sorted(KINDS)}")
    s = KINDS[kind](cfg, a.force)
    res = s["results"]
    print(f"{s['run_id']}: CV nDCG@10 = {res['cv_ndcg10']['mean']:.5f} "
          f"(sample SD {res['cv_ndcg10']['sd']:.5f}, SE {res['cv_ndcg10']['se']:.5f}, k=5 folds)")
    return s


if __name__ == "__main__":
    main()
