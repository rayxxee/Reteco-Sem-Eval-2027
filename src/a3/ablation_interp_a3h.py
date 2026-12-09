"""
src/a3/ablation_interp_a3h.py
Phase 4: ablation interpretation table with the master-prompt verdict rules, feature importance
(LightGBM gain + exact TreeSHAP via pred_contrib, averaged over seeds 42-46) and feature coverage.

Verdict rules (Δ = variant - reference; negative => the removed/replaced component helps):
  consistent contributor  CI excludes 0, Δ<0, same sign in >=2/3 domains and >=4/5 seeds
  negative contributor    CI excludes 0, Δ>0, same sign in >=2/3 domains and >=4/5 seeds
  weak / suggestive       same sign in >=2/3 domains and >=4/5 seeds (or deterministic), CI includes 0
  inconclusive / inactive otherwise (coverage explanation added where it applies)

    python -m src.a3.ablation_interp_a3h   -> outputs/a3/hybrid/results/{ablation_table,feature_importance,coverage}.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.a2.features_a2 import FEATURE_COLUMNS
from src.a3 import candidates as C
from src.a3 import metrics
from src.a3.ablations_a3h import DENSE, LEXICAL, TEMPORAL
from src.a3.core import ROOT, SEEDS
from src.a3.dev_eval import load_dev_pool, load_train_pool
from src.a3.results_a3h import OUT, cv_macro, load_dev

HYP = {
    "A1_no_temporal": ("temporal features (11)", "H3: no measurable effect; features almost always inactive"),
    "A2_no_dense": ("dense features (5)", "dense signal is the largest contributor"),
    "A3_no_lexical": ("lexical features (7)", "lexical features add little beyond dense (may hurt: BM25 candidates are mostly noise)"),
    "A4_pointwise": ("listwise LambdaRank objective (vs binary log-loss)", "listwise optimisation of nDCG helps"),
    "A5a_pool_bm25at50": ("union pool (vs BM25@50)", "H1: BM25@50 pool cripples the reranker (recall ceiling)"),
    "A5b_pool_dense100": ("union pool (vs Dense@100)", "H1: union ≈ dense-only pool"),
    "A10a_dense_only": ("non-dense features (vs dense features only)", "does a tree on dense features alone recover dense ranking?"),
    "A10b_dense_temporal": ("lexical features (vs dense+temporal only)", "temporal on top of dense adds nothing"),
    "A11_neg10": ("50 negatives/query (vs 10)", "negative sampling ratio matters little"),
    "A11_neg25": ("50 negatives/query (vs 25)", "negative sampling ratio matters little"),
    "A11_neg100": ("50 negatives/query (vs 100)", "negative sampling ratio matters little"),
    "A11_negall": ("50 negatives/query (vs all)", "negative sampling ratio matters little"),
    "P_CEonly": ("dense anchor in Proposed (final) (α=0.3 vs 0)", "the dense anchor helps the cross-encoder"),
    "P_BGE": ("MiniLM cross-encoder (vs BGE-reranker-base)", "CE model choice matters (MiniLM chosen by CV)"),
    "P_densepool": ("union pool in Proposed (final) (vs Dense@100)", "H1: union ≈ dense-only pool"),
}


def seed_signs(dev, a, b):
    fa, fb = dev[dev.system == a], dev[dev.system == b]
    seeds = sorted(set(fa.seed) - {-1})
    if not seeds:
        return np.nan, 0
    signs = []
    for s in seeds:
        xa = metrics.macro(fa[fa.seed == s])["macro"]["ndcg10"]
        xb = metrics.macro(fb[fb.seed == s] if s in set(fb.seed) else fb)["macro"]["ndcg10"]
        signs.append(np.sign(xa - xb))
    return signs, len(seeds)


def verdict(delta, lo, hi, dom_same, seed_same, n_seeds, coverage_note="", dev_cv_agree=True):
    """Verdict rules of Sec. 7.1. A sign must hold on dev (>=2/3 domains, >=4/5 seeds) AND agree with the sign of
    the corrected train-CV delta (we only trust conclusions that hold on both); otherwise the result is inconclusive."""
    stable_dev = dom_same >= 2 and (n_seeds == 0 or seed_same >= 4)
    stable = stable_dev and dev_cv_agree
    excl = lo > 0 or hi < 0
    if excl and stable:
        return "consistent contributor" if delta < 0 else "negative contributor"
    if stable:
        return "weak / suggestive"
    if stable_dev and not dev_cv_agree and not coverage_note:
        coverage_note = "dev and CV signs disagree"
    return "inconclusive / inactive" + (f" ({coverage_note})" if coverage_note else "")


def rederive_verdicts():
    """Re-apply verdict() to the numbers already stored in ablation_table.csv (no retraining, no new runs)."""
    path = OUT / "ablation_table.csv"
    t = pd.read_csv(path, float_precision="round_trip")
    old = t.verdict.copy()

    def one(r):
        note = r.verdict[r.verdict.index("(") + 1:-1] if r.verdict.startswith("inconclusive / inactive (") else ""
        if note == "dev and CV signs disagree":
            note = ""
        n = 0 if r.seeds_same_sign == "deterministic" else int(str(r.seeds_same_sign).split("/")[1])
        seed_same = 0 if n == 0 else int(str(r.seeds_same_sign).split("/")[0])
        return verdict(r.delta_dev_macro, r.ci_lo, r.ci_hi, int(str(r.domains_same_sign).split("/")[0]), seed_same, n,
                       note, bool(r.same_sign_dev_cv))
    t["verdict"] = t.apply(one, axis=1)
    for a, o, v in zip(t.ablation, old, t.verdict):
        if o != v:
            print(f"verdict changed: {a}: {o[:40]} -> {v[:60]}")
    t.to_csv(path, index=False)


def coverage(tr, dv):
    rows = []
    for split, pool in (("train", tr), ("dev", dv)):
        for f in FEATURE_COLUMNS:
            rows.append({"split": split, "feature": f, "group": "temporal" if f in TEMPORAL else
                         "dense" if f in DENSE else "lexical" if f in LEXICAL else "other",
                         "frac_nonzero_pairs": float((pool[f].fillna(0) != 0).mean()),
                         "frac_queries_any_nonzero": float(pool.groupby("query_id")[f].apply(lambda s: (s.fillna(0) != 0).any()).mean())})
    return pd.DataFrame(rows)


def importance(tr, dv):
    rows = []
    specs = {"S5": (FEATURE_COLUMNS, {"n_estimators": 50, "num_leaves": 31, "max_negatives": 50}),
             "C4": (FEATURE_COLUMNS + C.ce_cols(["minilm"]), {"n_estimators": 50, "num_leaves": 15, "max_negatives": 25})}
    for name, (feats, cfg) in specs.items():
        gains, shaps = [], []
        for s in SEEDS:
            m = C._system_feats(cfg, feats).fit(tr, seed=s, fold=0)
            b = m.model.booster_
            g = b.feature_importance("gain")
            gains.append(g / g.sum())
            contrib = b.predict(dv[feats].to_numpy(dtype=np.float32), pred_contrib=True)[:, :-1]
            shaps.append(np.abs(contrib).mean(axis=0))
        for i, f in enumerate(feats):
            rows.append({"model": name, "feature": f, "gain_share": float(np.mean([g[i] for g in gains])),
                         "mean_abs_shap_dev": float(np.mean([x[i] for x in shaps])),
                         "shap_sd_over_seeds": float(np.std([x[i] for x in shaps], ddof=1))})
    df = pd.DataFrame(rows)
    df["rank_shap"] = df.groupby("model").mean_abs_shap_dev.rank(ascending=False).astype(int)
    return df.sort_values(["model", "rank_shap"])


def a13_year_subset(dev, cvq, tr, dv):
    """A13 (descriptive): systems on queries with vs without a year, dev and corrected train-CV."""
    yq = {**tr.groupby("query_id").has_year_query.max().to_dict(), **dv.groupby("query_id").has_year_query.max().to_dict()}
    rows = []
    for src, frame in (("dev", dev), ("cv", cvq)):
        for sysn in ("S5_ref", "A1_no_temporal", "P_final", "Dense256"):
            g = frame[frame.system == sysn].copy()
            g["has_year"] = g.query_id.map(yq).astype(bool)
            for hy, gg in g.groupby("has_year"):
                per_q = gg.groupby("query_id").ndcg10.mean()
                rows.append({"source": src, "system": sysn, "has_year": hy, "n_queries": len(per_q),
                             "mean_ndcg10": float(per_q.mean())})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "a13_year_subset.csv", index=False)
    return out


def main():
    dev = load_dev()
    sig = pd.read_csv(OUT / "significance.csv")
    cvq = pd.read_csv(OUT / "cv_per_query_all.csv", dtype={"query_id": str})
    tr, dv = load_train_pool(), load_dev_pool()
    cov = coverage(tr, dv)
    cov.to_csv(OUT / "coverage.csv", index=False)
    dcov = cov[cov.split == "dev"].set_index("feature").frac_nonzero_pairs
    yq = float(dv.groupby("query_id").has_year_query.max().mean())
    recall = pd.read_csv(ROOT / "outputs/a3/ablations/pool_recall.csv")
    rows = []
    for a, (comp, hyp) in HYP.items():
        ref = "P_final" if a.startswith("P_") else "S5_ref"
        r = sig[(sig.A == a) & (sig.B == ref)].iloc[0]
        da = dev[dev.system == a].groupby(["domain"]).ndcg10.mean() - dev[dev.system == ref].groupby(["domain"]).ndcg10.mean()
        dom_signs = np.sign(da.round(12))
        main_sign = np.sign(r.delta_macro)
        dom_same = int((dom_signs == main_sign).sum())
        ss, n = seed_signs(dev, a, ref)
        seed_same = int(sum(np.array(ss) == main_sign)) if n else 0
        cv_d = cv_macro(cvq[cvq.system == a]) - cv_macro(cvq[cvq.system == ref])
        note = ""
        if a in ("A1_no_temporal", "A10b_dense_temporal"):
            note = (f"query-year match (year_overlap) non-zero on {dcov['year_overlap']:.1%} of dev pairs; "
                    f"{yq:.0%} of dev queries contain a year; range features never fire; distance features take "
                    f"the sentinel 100 when the query has no year")
        row = {"ablation": a, "component_tested": comp, "hypothesis": hyp,
               "delta_dev_macro": r.delta_macro, "ci_lo": r.ci_lo, "ci_hi": r.ci_hi, "p_holm": r.p_holm,
               "delta_cv": cv_d, "same_sign_dev_cv": bool(np.sign(cv_d) == main_sign),
               "domains_same_sign": f"{dom_same}/3", "seeds_same_sign": f"{seed_same}/{n}" if n else "deterministic",
               "per_domain": "; ".join(f"{d} {v:+.3f}" for d, v in da.items()),
               "verdict": verdict(r.delta_macro, r.ci_lo, r.ci_hi, dom_same, seed_same, n, note,
                                  bool(np.sign(cv_d) == main_sign))}
        if a.startswith("A5") or a == "P_densepool":
            pool = {"A5a_pool_bm25at50": "bm25@50", "A5b_pool_dense100": "dense@100", "P_densepool": "dense@100"}[a]
            rr = recall[(recall.domain == "macro")].set_index(["split", "pool"]).recall
            row["pool_recall_dev"] = f"{pool} {rr[('dev', pool)]:.3f} vs union {rr[('dev', 'union')]:.3f}"
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "ablation_table.csv", index=False)
    print(a13_year_subset(dev, cvq, tr, dv).round(4).to_string(index=False))
    imp = importance(tr, dv)
    imp.to_csv(OUT / "feature_importance.csv", index=False)
    pd.set_option("display.width", 250)
    print(t[["ablation", "delta_dev_macro", "ci_lo", "ci_hi", "p_holm", "delta_cv", "domains_same_sign",
             "seeds_same_sign", "verdict"]].round(4).to_string(index=False))
    print(imp.groupby("model").head(8)[["model", "feature", "gain_share", "mean_abs_shap_dev", "rank_shap"]].round(4).to_string(index=False))
    print(cov[cov.split == "dev"].groupby("group")[["frac_nonzero_pairs", "frac_queries_any_nonzero"]].mean().round(4))


if __name__ == "__main__":
    import sys
    rederive_verdicts() if "--verdicts-only" in sys.argv else main()
