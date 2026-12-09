"""
src/a3/selection_addendum.py
Post-freeze addendum (requested by the user after the freeze at b7e9f0c): the selection used C1 = 50x15x50
(corrected best of the A2 grid, per the user's CP2-1 item 4), while the full C1 grid's best seed-42 config
(outputs/a3/cv/cv_c1_c3.csv) is 50x7 / all negatives. This recomputes the C5-vs-C1 paired CI with that config,
seed-averaged over seeds 42-46, with exactly the selection's OOF code and bootstrap (same resamples/seed).

Writes only NEW files; the frozen selection (selection.json, selection_table.csv, bootstrap.csv,
oof_per_query.csv) is read, never written.

    python -m src.a3.selection_addendum
      -> outputs/a3/selection/addendum_c1_gridbest.json, addendum_c1_gridbest_oof.csv
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from src.a3 import cv_corrected as cv
from src.a3 import selection as S
from src.a3.core import SEEDS, seed_stats


def main():
    grid = pd.read_csv(S.CVD / "cv_c1_c3.csv")
    c1 = grid[grid.candidate == "C1"]
    b = c1.loc[c1.cv_mean.idxmax()]
    cfg = {"n_estimators": int(b.n_estimators), "num_leaves": int(b.num_leaves), "max_negatives": S._neg(b.max_negatives)}
    pool, folds = cv.load_pool("train"), cv.load_folds()
    rows, seed_cv = [], []
    for s in SEEDS:
        r = S.oof("C1", cfg, pool, folds, s)
        rows.append(r.per_query[["query_id", "domain", "fold", "ndcg10"]].assign(seed=s))
        seed_cv.append(r.stats["mean"])
        print(f"C1 {cfg} seed {s}: {r.stats['mean']:.5f}")
    oof = pd.concat(rows, ignore_index=True)
    oof.to_csv(S.SEL / "addendum_c1_gridbest_oof.csv", index=False)
    c1q = oof.groupby(["query_id", "domain"], as_index=False)["ndcg10"].mean().set_index("query_id")

    frozen = pd.read_csv(S.SEL / "oof_per_query.csv", dtype={"query_id": str})
    c5q = frozen[frozen.candidate == "C5"].groupby("query_id")["ndcg10"].mean()
    c1_frozen = frozen[frozen.candidate == "C1"].groupby("query_id")["ndcg10"].mean()
    assert set(c5q.index) == set(c1q.index) and len(c1q) == 73
    diff = pd.DataFrame({"domain": c1q["domain"], "d": c5q.reindex(c1q.index) - c1q["ndcg10"]})
    boot = S.paired_bootstrap(diff)
    boot_frozen = S.paired_bootstrap(pd.DataFrame({"domain": c1q["domain"],
                                                   "d": c5q.reindex(c1q.index) - c1_frozen.reindex(c1q.index)}))
    st = seed_stats(seed_cv)
    sel = json.loads((S.SEL / "selection.json").read_text(encoding="utf-8"))
    out = {"c1_gridbest_config": cfg, "c1_gridbest_seed42_cv": float(b.cv_mean),
           "c1_gridbest_cv_seedavg": st["mean"], "c1_gridbest_cv_sd": st["sd"], "seeds": SEEDS,
           "c5_vs_c1_gridbest": boot, "c5_vs_c1_frozen_recheck": boot_frozen,
           "frozen_step_c5_vs_c1": sel["steps"][0],
           "selection_unchanged": (not boot["includes_0"]) and sel["chosen"] == "C5",
           "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "frozen_commit": "b7e9f0c"}
    (S.SEL / "addendum_c1_gridbest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("c1_gridbest_config", "c1_gridbest_cv_seedavg", "selection_unchanged")}))
    print("C5 - C1(gridbest):", {k: round(v, 4) for k, v in boot.items() if isinstance(v, float)})
    print("recheck C5 - C1(frozen):", {k: round(v, 4) for k, v in boot_frozen.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
