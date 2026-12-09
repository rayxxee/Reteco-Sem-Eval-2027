"""
src/a3/cv_report.py
Checkpoint-2 report: corrected train-CV of references and candidates C1-C3 (train only).

Reads the grid tables written by `python -m src.a3.experiments` (outputs/a3/cv/*.csv) and the
reference registry entries, re-runs the best config of each candidate over seeds 42-46
(seed sensitivity), and writes:
  outputs/a3/cv/cv_summary.csv        one row per reference / candidate-best
  outputs/a3/cv/a2_grid_old_vs_corrected.csv
  outputs/a3/cv/seed_sensitivity.csv
  outputs/a3/cv/CV_REPORT.md
No dev data is read.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.a3 import candidates as C
from src.a3 import cv_corrected as cv
from src.a3.core import REGISTRY, ROOT, SEEDS, fold_stats, seed_stats

CV = ROOT / "outputs" / "a3" / "cv"
REFS = ["dense256", "dense512", "bm25_clean", "tfidf", "bm25"]
import sys
FORCE = "--force" in sys.argv
SIMPLICITY = {"C1": 1, "C3": 2, "C2": 3}   # A3_HYBRID_PLAN §3 tie order (C5, C4 later)


def _ref_rows():
    rows = []
    for name in REFS:
        s = sorted(REGISTRY.glob(f"cv_ref_{name}-*/summary.json"))[-1]
        r = json.loads(s.read_text(encoding="utf-8"))["results"]
        pdm = r["fold_per_domain_ndcg10"]
        rows.append({"system": f"ref:{name}", "kind": "reference", "provenance": r["provenance"],
                     "config": "", "cv_mean": r["cv_ndcg10"]["mean"], "cv_sd": r["cv_ndcg10"]["sd"],
                     "cv_se": r["cv_ndcg10"]["se"], "folds": json.dumps([round(x, 5) for x in r["fold_ndcg10"]]),
                     **{f"cv_{d}": float(np.mean([f[d] for f in pdm])) for d in pdm[0]}})
    return rows


def _cfg(row, keys):
    return {k: (row[k] if not isinstance(row[k], (np.integer, np.floating)) else row[k].item()) for k in keys}


def _cand_row(name, df, keys):
    b = df.loc[df["cv_mean"].idxmax()]
    return {"system": name, "kind": "candidate", "provenance": "A3 (this work)",
            "config": json.dumps(_cfg(b, keys)), "cv_mean": b["cv_mean"], "cv_sd": b["cv_sd"], "cv_se": b["cv_se"],
            "folds": b["folds"], **{c: b[c] for c in b.index if c.startswith("cv_") and c not in
                                    ("cv_mean", "cv_sd", "cv_se")}}


def _to_cfg(b):
    m = b["max_negatives"]
    return {"n_estimators": int(b["n_estimators"]), "num_leaves": int(b["num_leaves"]),
            "max_negatives": None if str(m) == "all" else int(m)}


def seed_sensitivity(c1, c2, c3, pool, folds):
    if (CV / "seed_sensitivity.csv").exists() and not FORCE:
        return pd.read_csv(CV / "seed_sensitivity.csv")
    rows = []
    b1, b2, b3 = (d.loc[d["cv_mean"].idxmax()] for d in (c1, c2, c3))
    for s in SEEDS:
        p1 = C.fold_predictions(_to_cfg(b1), pool, folds, s)
        r1 = C.score_predictions(p1, folds)
        p2 = C.fold_predictions(_to_cfg(b2), pool, folds, s, init_scale=float(b2["init_lambda"]))
        r2 = C.score_predictions(p2, folds)
        p3 = C.fold_predictions(_to_cfg(b3), pool, folds, s)
        for v in p3.values():
            v["mix"] = b3["alpha"] * v["dense_score_norm"].to_numpy() + (1 - b3["alpha"]) * C.qnorm(v, v["pred"].to_numpy())
        r3 = C.score_predictions(p3, folds, col="mix")
        for name, r in (("C1", r1), ("C2", r2), ("C3", r3)):
            rows.append({"candidate": name, "seed": s, "cv_mean": r.stats["mean"], "cv_se": r.stats["se"]})
    return pd.DataFrame(rows)


def main():
    c1 = pd.read_csv(CV / "cv_c1_c3.csv")
    c3 = pd.read_csv(CV / "cv_c3.csv")
    c2 = pd.read_csv(CV / "cv_c2.csv")
    a2 = pd.read_csv(CV / "cv_a2_grid.csv")
    keys = ["n_estimators", "num_leaves", "max_negatives"]
    rows = _ref_rows() + [_cand_row("C1 (S5 grid)", c1, keys),
                          _cand_row("C2 (dense init_score)", c2, keys + ["init_lambda"]),
                          _cand_row("C3 (dense/S5 interpolation)", c3, keys + ["alpha"])]
    summ = pd.DataFrame(rows)
    summ.to_csv(CV / "cv_summary.csv", index=False)

    # old vs corrected for the A2 grid
    old = pd.read_csv(ROOT / "outputs" / "a2" / "tables" / "cv_results_proposed.csv")
    comp = a2.merge(old[["n_estimators", "num_leaves", "mean_cv_ndcg10"]], on=["n_estimators", "num_leaves"])
    comp = comp.rename(columns={"mean_cv_ndcg10": "a2_reported_old", "old_cv_mean": "old_recomputed",
                                "cv_mean": "corrected"})
    comp["old_rank"] = comp["old_recomputed"].rank(ascending=False, method="min").astype(int)
    comp["corrected_rank"] = comp["corrected"].rank(ascending=False, method="min").astype(int)
    dense_old, dense_new = 0.300346913986014, summ.loc[summ.system == "ref:dense256", "cv_mean"].item()
    comp["old_minus_dense_old"] = comp["old_recomputed"] - dense_old
    comp["corrected_minus_dense"] = comp["corrected"] - dense_new
    comp = comp[["n_estimators", "num_leaves", "a2_reported_old", "old_recomputed", "corrected", "cv_se",
                 "old_rank", "corrected_rank", "old_minus_dense_old", "corrected_minus_dense"]]
    comp.to_csv(CV / "a2_grid_old_vs_corrected.csv", index=False)

    pool, folds = cv.load_pool("train"), cv.load_folds()
    ss = seed_sensitivity(c1, c2, c3, pool, folds)
    ss.to_csv(CV / "seed_sensitivity.csv", index=False)
    sagg = {c: seed_stats(g["cv_mean"]) for c, g in ss.groupby("candidate")}

    # within-1-SE tie rule (informational; the frozen decision is made at checkpoint 4)
    cands = summ[summ.kind == "candidate"].copy()
    cands["tag"] = cands["system"].str[:2]
    best = cands.loc[cands["cv_mean"].idxmax()]
    within = cands[cands["cv_mean"] >= best["cv_mean"] - best["cv_se"]]
    simplest = within.sort_values("tag", key=lambda s: s.map(SIMPLICITY)).iloc[0]

    f = lambda x: f"{x:.4f}"  # noqa: E731
    md = ["# Checkpoint 2: corrected train-CV (references + C1–C3)", "",
          "Train data only (73 queries, frozen folds `data/splits/train_cv_folds.csv`). Each held-out fold is scored against the "
          "full official train qrels, domain-macro nDCG@10; mean, **sample SD** and **SE = SD/√5** over the 5 folds. "
          "Model seed 42 for the grids. No dev data was read. Per-domain columns: per-domain CV = mean over folds of "
          "within-fold domain means (they average exactly to the CV column).", "",
          "## Summary (best configuration per candidate)", "",
          "| System | Provenance | CV nDCG@10 | SD | SE | quant | law | workplace | Config |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in summ.sort_values("cv_mean", ascending=False).iterrows():
        md.append(f"| {r.system} | {r.provenance} | {f(r.cv_mean)} | {f(r.cv_sd)} | {f(r.cv_se)} | "
                  f"{f(r.cv_quant)} | {f(r.cv_law)} | {f(r.cv_workplace)} | `{r.config}` |")
    md += ["", "## Seed sensitivity of each candidate's best config (seeds 42–46, same folds)", "",
           "| Candidate | mean CV over seeds | sample SD over 5 seeds | min | max |", "|---|---|---|---|---|"]
    for c, r in sagg.items():
        v = ss[ss.candidate == c]["cv_mean"]
        md.append(f"| {c} | {f(r['mean'])} | {f(r['sd'])} | {f(v.min())} | {f(v.max())} |")
    md += ["", "## Tie rule preview (A3_HYBRID_PLAN §3; NOT the frozen selection)", "",
           f"Best: **{best.system}** ({f(best.cv_mean)}, SE {f(best.cv_se)}). Candidates within 1 SE: "
           f"{', '.join(within.system)}. Simplest within 1 SE: **{simplest.system}**. "
           "C4/C5 (cross-encoder) are not yet evaluated, so no selection is made here.", "",
           "## A2 grid: old (pool-only qrels, query mean, no-gold queries dropped) vs corrected", "",
           "| n_est | leaves | A2 reported | old (recomputed) | corrected | SE | rank old→corr | old − dense(old 0.3003) | corrected − dense (0.2261) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for _, r in comp.sort_values("corrected", ascending=False).iterrows():
        md.append(f"| {int(r.n_estimators)} | {int(r.num_leaves)} | {f(r.a2_reported_old)} | {f(r.old_recomputed)} | {f(r.corrected)} | "
                  f"{f(r.cv_se)} | {int(r.old_rank)}→{int(r.corrected_rank)} | {r.old_minus_dense_old:+.4f} | {r.corrected_minus_dense:+.4f} |")
    n_beat_old = int((comp.old_minus_dense_old > 0).sum())
    n_beat_new = int((comp.corrected_minus_dense > 0).sum())
    md += ["", f"Configurations beating dense: **{n_beat_old}/12 under the old scoring, {n_beat_new}/12 corrected.** "
           f"Max |old recomputed − A2 reported| = {(comp.old_recomputed - comp.a2_reported_old).abs().max():.2e}."]
    (CV / "CV_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
