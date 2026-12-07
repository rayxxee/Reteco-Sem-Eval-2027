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


KINDS = {"cv_reference": run_cv_reference}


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
