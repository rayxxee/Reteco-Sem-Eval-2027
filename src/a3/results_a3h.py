"""
src/a3/results_a3h.py
Phase 3: results and statistical analysis (PROTOCOL_A3.md §4). Reads the dev / ablation / CV outputs.

    python -m src.a3.results_a3h      -> outputs/a3/hybrid/results/*.csv
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from src.a2.rerank_a2 import evaluate_predictions_to_run
from src.a3 import cv_corrected as cv
from src.a3 import metrics
from src.a3 import stats_a3h as S
from src.a3.core import N_FOLDS, ROOT, SEEDS

OUT = ROOT / "outputs" / "a3" / "hybrid" / "results"
DEV = ROOT / "outputs" / "a3" / "dev" / "per_query.csv"
ABL_DEV = ROOT / "outputs" / "a3" / "ablations" / "dev_per_query.csv"
ABL_CV = ROOT / "outputs" / "a3" / "ablations" / "cv_per_query.csv"
P = "proposed_final"

LABELS = {  # display names (provenance in systems.csv)
    "proposed_final": "Proposed (final)", "Dense256": "Dense-256", "Dense512": "Dense-512 (prior team)",
    "S5": "S5 (A2 LambdaRank)", "S3": "S3 (A2 pointwise)", "BM25": "BM25", "TFIDF": "TF-IDF",
    "C1": "C1 (S5 re-tuned)", "C2": "C2 (dense init_score)", "C3": "C3 (dense/S5 interp.)",
    "C4": "C4 (S5 + CE features)", "E1_minilm": "E1 MiniLM (zero-shot)", "E1_bge": "E1 BGE-reranker (zero-shot)",
    "BM25_clean": "BM25-Clean (prior team)", "CE_MiniLM_k20_prior": "CE-MiniLM@20 (prior team)",
    "CE_BGE_k20_prior": "CE-BGE@20 (prior team)", "FT_BGE_hardneg": "FT-BGE (prior team)",
    "PriorTeamA3_system": "Prior-team-A3 system", "S1_random": "S1 random", "S1_len_shortest": "S1 shortest-first",
    "S1_len_longest": "S1 longest-first", "S5_harness": "S5 (retrained, A3 harness)",
}
PRIMARY = [(P, "Dense256"), (P, "S5"), (P, "S3"), (P, "BM25"), ("Dense256", "BM25"), (P, "Dense512")]
SECONDARY = ([(P, c) for c in ("C1", "C2", "C3", "C4", "E1_minilm", "E1_bge", "BM25_clean", "CE_MiniLM_k20_prior",
                                "CE_BGE_k20_prior", "FT_BGE_hardneg", "PriorTeamA3_system")]
             + [(a, "P_final") for a in ("P_CEonly", "P_BGE", "P_densepool")]
             + [(a, "S5_ref") for a in ("A1_no_temporal", "A2_no_dense", "A3_no_lexical", "A4_pointwise",
                                         "A5a_pool_bm25at50", "A5b_pool_dense100", "A10a_dense_only",
                                         "A10b_dense_temporal", "A11_neg10", "A11_neg25", "A11_neg100", "A11_negall")])


def load_dev() -> pd.DataFrame:
    d = pd.read_csv(DEV, dtype={"query_id": str})
    a = pd.read_csv(ABL_DEV, dtype={"query_id": str})
    return pd.concat([d, a], ignore_index=True)


def cv_per_query() -> pd.DataFrame:
    """Corrected train-CV per-query rows (system, seed, fold, query_id, domain, metrics) for main systems."""
    parts = [pd.read_csv(ABL_CV, dtype={"query_id": str})]
    folds = cv.load_folds()
    for name, ref in (("Dense256", "dense256"), ("BM25", "bm25"), ("TFIDF", "tfidf"), ("Dense512", "dense512"),
                      ("BM25_clean", "bm25_clean")):
        parts.append(cv.cv_reference(ref).per_query.assign(system=name, seed=-1))
    sel = pd.read_csv(ROOT / "outputs/a3/selection/oof_per_query.csv", dtype={"query_id": str})
    parts.append(sel.rename(columns={"candidate": "system"}).drop(columns=["config"]))
    # E1 on train (Dense-256 top-100 reranked by CE), deterministic
    from src.a3.dev_eval import load_train_pool
    tr = load_train_pool()
    for m in ("minilm", "bge"):
        for k in range(N_FOLDS):
            vq = folds[folds.fold == k]
            v = tr[tr.query_id.isin(set(vq.query_id)) & (tr.in_dense == 1)]
            parts.append(cv.score_fold(evaluate_predictions_to_run(v, v[f"ce_{m}"].to_numpy(), top_k=100), vq)
                         .assign(system=f"E1_{m}", seed=-1, fold=k))
    out = pd.concat(parts, ignore_index=True)
    out["system"] = out["system"].replace({"C5": "C5_oof"})
    return out


def cv_macro(g: pd.DataFrame, metric="ndcg10") -> float:
    """Canonical CV: within-fold domain-macro, mean over folds; seed-averaged."""
    return float(g.groupby(["seed", "fold", "domain"])[metric].mean().groupby(["seed", "fold"]).mean()
                 .groupby("seed").mean().mean())


def main_table(dev: pd.DataFrame, cvq: pd.DataFrame) -> pd.DataFrame:
    t = S.summary_table(dev[dev.system.isin(LABELS)])
    cvmap = {"proposed_final": "P_final", "S5": "S5_ref", "S5_harness": "S5_ref"}
    rows = []
    for _, r in t.iterrows():
        src = cvmap.get(r.system, r.system)
        g = cvq[cvq.system == src]
        r = r.to_dict()
        r["label"] = LABELS[r["system"]]
        r["cv_ndcg10"] = cv_macro(g) if len(g) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def robustness(dev: pd.DataFrame, cvq: pd.DataFrame) -> pd.DataFrame:
    """Sign of Δ = A - B across domains x metrics x {dev, CV} x seeds of the seeded side."""
    pairs = [(P, "Dense256", "P_final", "Dense256"), (P, "S5", "P_final", "S5_ref"),
             ("S5", "Dense256", "S5_ref", "Dense256"), ("C4", "Dense256", "C4", "Dense256"),
             (P, "C4", "P_final", "C4")]
    rows = []
    for a, b, ca, cb in pairs:
        for src, A, B, frame in (("dev", a, b, dev), ("cv", ca, cb, cvq)):
            fa, fb = frame[frame.system == A], frame[frame.system == B]
            seeds = sorted(set(fa.seed) | set(fb.seed) - {-1}) or [-1]
            for s in seeds:
                xa = fa[fa.seed == s] if s in set(fa.seed) else fa
                xb = fb[fb.seed == s] if s in set(fb.seed) else fb
                keys = ["query_id", "domain"] + (["fold"] if src == "cv" else [])
                ga = xa.groupby(keys)[S.METRICS[:4]].mean()
                gb = xb.groupby(keys)[S.METRICS[:4]].mean()
                for m in S.METRICS[:4]:
                    d = (ga[m] - gb[m].reindex(ga.index)).groupby(level="domain").mean()
                    if d.isna().any():          # metric not stored for this source (e.g. OOF files keep nDCG only)
                        continue
                    for dom, v in d.items():
                        rows.append({"comparison": f"{a} vs {b}", "source": src, "seed": s, "metric": m,
                                     "domain": dom, "delta": float(v), "sign": int(np.sign(round(v, 12)))})
                    rows.append({"comparison": f"{a} vs {b}", "source": src, "seed": s, "metric": m,
                                 "domain": "macro", "delta": float(d.mean()), "sign": int(np.sign(round(d.mean(), 12)))})
    return pd.DataFrame(rows)


def variance(dev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(S.RNG_SEED)
    for sysn in ["S5", "C1", "C2", "C3", "C4", "PriorTeamA3_system", "FT_BGE_hardneg", "proposed_final", "Dense256"]:
        g = dev[dev.system == sysn]
        seeds = sorted(set(g.seed))
        seed_macro = [metrics.macro(g[g.seed == s])["macro"]["ndcg10"] for s in seeds]
        q = g.groupby(["query_id", "domain"]).ndcg10.mean().reset_index()
        boot = np.zeros(S.N_BOOT)
        doms = sorted(q.domain.unique())
        for dm in doms:
            v = q[q.domain == dm].ndcg10.to_numpy()
            boot += v[rng.integers(0, len(v), size=(S.N_BOOT, len(v)))].mean(axis=1) / len(doms)
        rows.append({"system": sysn, "n_seeds": len(seeds),
                     "seed_sd": float(np.std(seed_macro, ddof=1)) if len(seeds) > 1 else np.nan,
                     "query_bootstrap_sd": float(boot.std(ddof=1))})
    return pd.DataFrame(rows)


TOKRE = re.compile(r"[A-Za-z0-9]+")


def subgroups(dev: pd.DataFrame) -> pd.DataFrame:
    lab = pd.read_csv(ROOT / "outputs/a3/hybrid/errors/error_labels.csv", dtype={"query_id": str})
    info = lab[lab.system == "Dense256"][["query_id", "domain", "has_year", "n_gold", "max_gold_subwords"]]
    from src.a3.core import DATA, DOMAINS
    from src.data_utils import load_queries_1a
    ql = {str(x["id"]): len(TOKRE.findall(x["query"].lower())) for d in DOMAINS for x in load_queries_1a(DATA / d, "dev")}
    info = info.assign(qlen=info.query_id.map(ql))
    info["qlen_tercile"] = pd.qcut(info.qlen, 3, labels=["short", "medium", "long"]).astype(str)
    info["n_gold_bin"] = info.n_gold.map(lambda n: "1" if n == 1 else ("2" if n == 2 else ">=3"))
    info["gold_gt256"] = info.max_gold_subwords > 256
    sc = {s: dev[dev.system == s].groupby("query_id").ndcg10.mean() for s in ("Dense256", "S5", P, "C4")}
    rows = []
    for col in ("domain", "has_year", "n_gold_bin", "qlen_tercile", "gold_gt256"):
        for val, g in info.groupby(col):
            q = g.query_id
            rows.append({"subgroup": col, "value": str(val), "n": len(g),
                         **{f"ndcg10_{k}": float(v.reindex(q).mean()) for k, v in sc.items()},
                         "delta_P_minus_Dense": float((sc[P].reindex(q) - sc["Dense256"].reindex(q)).mean()),
                         "delta_S5_minus_Dense": float((sc["S5"].reindex(q) - sc["Dense256"].reindex(q)).mean())})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = load_dev()
    cvq = cv_per_query()
    cvq.to_csv(OUT / "cv_per_query_all.csv", index=False)
    mt = main_table(dev, cvq)
    mt.to_csv(OUT / "main_table.csv", index=False)
    lab = lambda a, b: f"{LABELS.get(a, a)} vs {LABELS.get(b, b)}"  # noqa: E731
    prim = S.run_family(dev, [(a, b, lab(a, b)) for a, b in PRIMARY], "primary")
    sec = S.run_family(dev, [(a, b, lab(a, b)) for a, b in SECONDARY], "secondary")
    pd.concat([prim, sec]).to_csv(OUT / "significance.csv", index=False)
    rob = robustness(dev, cvq)
    rob.to_csv(OUT / "robustness_long.csv", index=False)
    rs = rob.groupby(["comparison", "source"]).sign.agg(n="size", positive=lambda s: int((s > 0).sum()),
                                                         negative=lambda s: int((s < 0).sum())).reset_index()
    rs.to_csv(OUT / "robustness_summary.csv", index=False)
    variance(dev).to_csv(OUT / "variance.csv", index=False)
    subgroups(dev).to_csv(OUT / "subgroups.csv", index=False)
    pd.set_option("display.width", 250)
    print(mt[["label", "n_seeds", "ndcg10", "ndcg10_sd", "cv_ndcg10"]].sort_values("ndcg10", ascending=False).round(4).to_string(index=False))
    print(pd.concat([prim, sec])[["family", "comparison", "delta_macro", "ci_lo", "ci_hi", "p_holm", "W", "T", "L"]].round(4).to_string(index=False))
    print(rs.to_string(index=False))


if __name__ == "__main__":
    main()
