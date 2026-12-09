"""
src/a3/phase0_repro.py
Phase 0 exact-reproduction driver (A3).

Re-scores saved A1/A2 runs and re-predicts the saved A2 LightGBM checkpoints on
regenerated features, then compares every number with the value claimed in the
A2 output tables. Also re-scores the saved runs of the pre-existing A3 work.

Writes ONLY under outputs/a3/phase0/. Never writes to outputs/a2/.

Every run is scored with two evaluators:
  * current  : src/a2/eval_utils.py at HEAD (after the A3 commit 1bf52a3 "D1" fix)
  * legacy   : src/a2/eval_utils.py as of commit 716d028 (the evaluator A2 used),
               loaded from git at runtime, so we can see whether D1 changed any number.

Prerequisites (see outputs/a3/phase0/AUDIT.md):
  data/raw/track1_tempo/{quant,law,workplace}/   (RETECO v1.1, HF rev c21e10ba)
  outputs/runs/{bm25_official,tfidf,dense}_{dom}_{split}.trec   (from RETECO_Submission_Code.zip)
  data/processed/a2/features_{train,dev}.parquet  (python -m src.a2.candidates; python -m src.a2.features_a2)

Usage:
  python -m src.a3.phase0_repro [--rerun-bm25]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_qrels, load_queries_1a  # noqa: E402
from src.a2 import eval_utils as eval_current  # noqa: E402
from src.a2.eval_utils import read_trec_run  # noqa: E402

DOMAINS = ["quant", "law", "workplace"]
SEEDS = [42, 43, 44, 45, 46]
METRICS = ["ndcg_cut_10", "recall_10", "map_cut_10", "recip_rank"]
TOL = 1e-4
LEGACY_EVAL_COMMIT = "716d028"
DATA = ROOT / "data" / "raw" / "track1_tempo"
OUT = ROOT / "outputs" / "a3" / "phase0"
A2T = ROOT / "outputs" / "a2" / "tables"

ROWS: list[dict] = []


# ── evaluators ────────────────────────────────────────────────────────────────
def load_legacy_eval() -> types.ModuleType:
    src = subprocess.check_output(
        ["git", "show", f"{LEGACY_EVAL_COMMIT}:src/a2/eval_utils.py"], cwd=ROOT, text=True
    )
    mod = types.ModuleType("eval_utils_legacy")
    exec(compile(src, f"eval_utils@{LEGACY_EVAL_COMMIT}", "exec"), mod.__dict__)
    return mod


EVALS = {"current": eval_current, "legacy": None}


def score(run: dict, qrels_by_dom: dict, which: str):
    ev = EVALS[which]
    per_dom = {d: ev.evaluate_run_per_query(run, qrels_by_dom[d]) for d in qrels_by_dom}
    agg = ev.aggregate_scores(per_dom)
    return per_dom, agg


def add_rows(system, seed, agg_cur, agg_leg, claims: dict, source: str, note: str = ""):
    """claims: {(metric, domain_or_'macro'): value}"""
    for (metric, dom), claimed in claims.items():
        cur = agg_cur["macro"][metric] if dom == "macro" else agg_cur["per_domain"][dom][metric]
        leg = agg_leg["macro"][metric] if dom == "macro" else agg_leg["per_domain"][dom][metric]
        d = abs(cur - claimed) if claimed is not None else np.nan
        ROWS.append({
            "system": system, "seed": seed, "metric": metric, "domain": dom,
            "claimed": claimed, "reproduced": round(cur, 5), "reproduced_legacy_eval": round(leg, 5),
            "abs_delta": round(d, 6) if claimed is not None else None,
            "pass": bool(d <= TOL) if claimed is not None else None,
            "source": source, "note": note,
        })


def qrels_all(split: str, domains=DOMAINS) -> dict:
    return {d: load_qrels(DATA / d, split) for d in domains}


def read_domain_runs(pattern: str, domains=DOMAINS) -> dict:
    run = {}
    for d in domains:
        run.update(read_trec_run(Path(pattern.format(dom=d))))
    return run


# ── 1-2. A1/A2 deterministic baselines from saved trec runs ───────────────────
def check_baselines(dev_q):
    base = pd.read_csv(A2T / "baselines_all.csv")
    name_map = {"BM25": "bm25_official", "TF-IDF": "tfidf", "Dense (bge-small)": "dense"}
    for model, prefix in name_map.items():
        run = read_domain_runs(str(ROOT / "outputs" / "runs" / f"{prefix}_{{dom}}_dev.trec"))
        _, a_cur = score(run, dev_q, "current")
        _, a_leg = score(run, dev_q, "legacy")
        claims = {}
        for _, r in base[base["Model"] == model].iterrows():
            for dom in DOMAINS:
                claims[(r["Metric"], dom)] = float(r[dom])
            claims[(r["Metric"], "macro")] = float(r["Macro"])
        add_rows(model, "deterministic", a_cur, a_leg, claims,
                 f"outputs/runs/{prefix}_*_dev.trec vs outputs/a2/tables/baselines_all.csv")


def rerun_starter_bm25(dev_q):
    """Re-run starter_kit/bm25.py (k1=0.9, b=0.4) from scratch on dev; compare to saved run + claim."""
    sys.path.insert(0, str(ROOT / "starter_kit" / "starter_kit"))
    import bm25 as sk_bm25  # noqa: E402
    run, identical, total = {}, 0, 0
    t0 = time.time()
    for d in DOMAINS:
        ids, texts = load_corpus(DATA / d)
        idx = sk_bm25.BM25(ids, texts, k1=0.9, b=0.4)
        saved = read_trec_run(ROOT / "outputs" / "runs" / f"bm25_official_{d}_dev.trec")
        for q in load_queries_1a(DATA / d, "dev"):
            res = idx.search(q["query"], top_k=100)
            run[q["id"]] = res
            total += 1
            identical += int([x for x, _ in res] == [x for x, _ in saved.get(q["id"], [])])
    _, a_cur = score(run, dev_q, "current")
    _, a_leg = score(run, dev_q, "legacy")
    base = pd.read_csv(A2T / "baselines_all.csv")
    r = base[(base["Model"] == "BM25") & (base["Metric"] == "ndcg_cut_10")].iloc[0]
    claims = {("ndcg_cut_10", dom): float(r[dom]) for dom in DOMAINS}
    claims[("ndcg_cut_10", "macro")] = float(r["Macro"])
    add_rows("BM25 (starter_kit re-run)", "deterministic", a_cur, a_leg, claims,
             "starter_kit/starter_kit/bm25.py re-run vs baselines_all.csv",
             note=f"top-100 lists identical to saved run for {identical}/{total} queries; {time.time()-t0:.0f}s")


# ── 3. recall ceilings (compares regenerated candidate_recall.csv to the committed one) ──
def check_recall_ceilings():
    committed = pd.read_csv(pd.io.common.StringIO(subprocess.check_output(
        ["git", "show", "HEAD:outputs/a2/tables/candidate_recall.csv"], cwd=ROOT, text=True)))
    regen_path = OUT / "candidate_recall_regenerated.csv"
    regen = pd.read_csv(regen_path)
    rows = []
    for _, c in committed.iterrows():
        g = regen[(regen["split"] == c["split"]) & (regen["domain"] == c["domain"])].iloc[0]
        for col in ["bm25_top50_recall", "dense_top100_recall", "union_pool_recall", "pool_size_mean"]:
            d = abs(float(g[col]) - float(c[col]))
            tol = 0.05 if col == "pool_size_mean" else TOL
            ROWS.append({"system": f"Recall ceiling {col}", "seed": c["split"], "metric": col,
                         "domain": c["domain"], "claimed": c[col], "reproduced": g[col],
                         "reproduced_legacy_eval": None, "abs_delta": round(d, 6), "pass": bool(d <= tol),
                         "source": "data/processed/a2/candidates_*.parquet -> candidate_recall.csv vs committed",
                         "note": ""})


# ── 4-5. S3 / S5 from checkpoints on regenerated features ─────────────────────
def predict_runs(df: pd.DataFrame, booster_path: Path, features: list[str]):
    import lightgbm as lgb
    from src.a2.rerank_a2 import evaluate_predictions_to_run
    # Checkpoints are stored with LF in git but a Windows checkout with core.autocrlf=true
    # turns them into CRLF, which LightGBM's text parser rejects ("Model format error").
    # Normalise in memory; the files on disk are left untouched. (DEVIATIONS P0-14)
    text = booster_path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    b = lgb.Booster(model_str=text)
    preds = b.predict(df[features].values.astype(np.float32))
    return evaluate_predictions_to_run(df, preds, top_k=100), b


def same_ranking(run: dict, saved_path: Path) -> tuple[int, int]:
    saved = read_trec_run(saved_path)
    tot = len(saved)
    same = sum(int([d for d, _ in run.get(q, [])] == [d for d, _ in saved[q]]) for q in saved)
    return same, tot


def check_rerankers(dev_q):
    import yaml
    from src.a2.features_a2 import FEATURE_COLUMNS
    cfg = yaml.safe_load(open(ROOT / "configs" / "proposed.yaml", encoding="utf-8"))
    c_feats = cfg["classical_baseline"]["features"]
    dev_df = pd.read_parquet(ROOT / "data" / "processed" / "a2" / "features_dev.parquet")
    main = pd.read_csv(A2T / "main_results.csv")

    def parse(v):
        s = str(v).split("±")
        return float(s[0]), (float(s[1]) if len(s) > 1 else 0.0)

    col_map = {"ndcg_cut_10": None, "recall_10": "Recall@10", "map_cut_10": "MAP@10", "recip_rank": "MRR"}

    # per-seed claims for S5 come from ablation_per_query.csv (Full Proposed)
    apq = pd.read_csv(A2T / "ablation_per_query.csv")
    full = apq[apq["ablation"] == "Full Proposed"]
    mcol = {"ndcg_cut_10": "ndcg10", "recall_10": "recall10", "map_cut_10": "map10", "recip_rank": "mrr"}

    systems = [
        ("S3 Classical LightGBM", "classical_pointwise_seed{s}.txt", "classical_seed{s}.run",
         dev_df[dev_df["bm25_rank"] <= 50].copy(), c_feats, 4),
        ("S5 Proposed LambdaRank", "proposed_lambdarank_seed{s}.txt", "proposed_seed{s}.run",
         dev_df, FEATURE_COLUMNS, 5),
    ]
    for name, ck, rn, df, feats, main_row in systems:
        seed_aggs, seed_aggs_leg, perq_maxdiff = [], [], []
        for s in SEEDS:
            run, _ = predict_runs(df, ROOT / "outputs" / "a2" / "checkpoints" / ck.format(s=s), feats)
            same, tot = same_ranking(run, ROOT / "outputs" / "a2" / "runs" / rn.format(s=s))
            pq, a_cur = score(run, dev_q, "current")
            _, a_leg = score(run, dev_q, "legacy")
            seed_aggs.append(a_cur)
            seed_aggs_leg.append(a_leg)
            # also re-score the SAVED A2 run file (evaluator-only check)
            saved_run = read_trec_run(ROOT / "outputs" / "a2" / "runs" / rn.format(s=s))
            _, a_saved = score(saved_run, dev_q, "current")
            claims = {}
            note = f"re-predicted top-100 identical to saved A2 run for {same}/{tot} queries; " \
                   f"saved-run macro nDCG@10={a_saved['macro']['ndcg_cut_10']:.5f}"
            if name.startswith("S5"):
                f = full[full["seed"] == s]
                for m, c in mcol.items():
                    dom_means = {d: f[f["domain"] == d][c].mean() for d in DOMAINS}
                    for d in DOMAINS:
                        claims[(m, d)] = round(dom_means[d], 5)
                    claims[(m, "macro")] = round(float(np.mean(list(dom_means.values()))), 5)
                # per-query check
                diffs = []
                for d in DOMAINS:
                    for _, r in f[f["domain"] == d].iterrows():
                        diffs.append(abs(pq[d][str(r["query_id"])]["ndcg_cut_10"] - r["ndcg10"]))
                perq_maxdiff.append(max(diffs))
                note += f"; max per-query |d nDCG@10| vs ablation_per_query.csv = {max(diffs):.6f}"
            if not claims:  # no per-seed claim on file (S3): record the reproduced value + ranking check
                claims = {("ndcg_cut_10", "macro"): None}
            add_rows(name, s, a_cur, a_leg, claims,
                     f"outputs/a2/checkpoints/{ck.format(s=s)} on regenerated features_dev.parquet", note)

        # mean ± SD claims from main_results.csv
        r = main.iloc[main_row]
        claims_mean = {}
        for d in DOMAINS:
            claims_mean[("ndcg_cut_10", d)] = parse(r[f"{d}_ndcg10"])
        claims_mean[("ndcg_cut_10", "macro")] = parse(r["macro_ndcg10"])
        for m, c in col_map.items():
            if c:
                claims_mean[(m, "macro")] = parse(r[c])
        for (m, d), (cm, csd) in claims_mean.items():
            vals = [(a["macro"][m] if d == "macro" else a["per_domain"][d][m]) for a in seed_aggs]
            vals_l = [(a["macro"][m] if d == "macro" else a["per_domain"][d][m]) for a in seed_aggs_leg]
            mean, sd0, sd1 = float(np.mean(vals)), float(np.std(vals)), float(np.std(vals, ddof=1))
            for stat, claimed, rep, rep_l in [("mean", cm, mean, float(np.mean(vals_l))),
                                              ("sd_ddof0", csd, sd0, float(np.std(vals_l)))]:
                dd = abs(rep - claimed)
                ROWS.append({"system": name, "seed": f"5-seed {stat}", "metric": m, "domain": d,
                             "claimed": claimed, "reproduced": round(rep, 5),
                             "reproduced_legacy_eval": round(rep_l, 5), "abs_delta": round(dd, 6),
                             "pass": bool(dd <= TOL), "source": "outputs/a2/tables/main_results.csv",
                             "note": f"sample SD (ddof=1) would be {sd1:.5f}" if stat == "sd_ddof0" else ""})


# ── CV-qrels diagnostic (A2 CV used pool-only qrels) ─────────────────────────
def cv_qrels_diagnostic(train_q):
    from sklearn.model_selection import StratifiedGroupKFold
    tr = pd.read_parquet(ROOT / "data" / "processed" / "a2" / "features_train.parquet")
    uq = tr[["domain", "query_id"]].drop_duplicates().reset_index(drop=True)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(uq, uq["domain"], groups=uq["query_id"]))
    pool_qrels = {}
    for _, r in tr[tr["label"] > 0].iterrows():
        pool_qrels.setdefault(str(r["query_id"]), {})[str(r["doc_id"])] = 1
    full_qrels = {q: {d: 1 for d in docs} for dom in train_q for q, docs in train_q[dom].items()}
    res = {"pool_only_qrels_A2_method": [], "full_qrels_all_queries": [], "full_qrels_macro_by_domain": []}
    for _, vi in folds:
        vq = set(uq.iloc[vi]["query_id"])
        v = tr[tr["query_id"].isin(vq)]
        run = {str(q): [(str(r["doc_id"]), float(r["dense_score"]))
                        for _, r in g.sort_values("dense_score", ascending=False).head(100).iterrows()]
               for q, g in v.groupby("query_id")}
        a = eval_current.evaluate_run_per_query(run, {q: pool_qrels[q] for q in vq if q in pool_qrels})
        res["pool_only_qrels_A2_method"].append(np.mean([x["ndcg_cut_10"] for x in a.values()]))
        b = eval_current.evaluate_run_per_query(run, {q: full_qrels[q] for q in vq})
        res["full_qrels_all_queries"].append(np.mean([x["ndcg_cut_10"] for x in b.values()]))
        doms = uq.iloc[vi]
        dm = [np.mean([b[q]["ndcg_cut_10"] for q in doms[doms["domain"] == d]["query_id"]])
              for d in DOMAINS if (doms["domain"] == d).any()]
        res["full_qrels_macro_by_domain"].append(float(np.mean(dm)))
    # Re-run A2's CV for the winning config (50 trees, 31 leaves) exactly as rerank_a2.run_proposed_cv
    # does, and score each fold with BOTH qrels definitions.
    import lightgbm as lgb
    import yaml
    from src.a2.features_a2 import FEATURE_COLUMNS
    from src.a2.rerank_a2 import downsample_negatives_per_query, prepare_lgbm_data, evaluate_predictions_to_run
    p = yaml.safe_load(open(ROOT / "configs" / "proposed.yaml", encoding="utf-8"))["proposed_system"]
    s5 = {"pool_only_qrels_A2_method": [], "full_qrels_all_queries": []}
    for fi, (ti, vi) in enumerate(folds):
        tq, vq = set(uq.iloc[ti]["query_id"]), set(uq.iloc[vi]["query_id"])
        f_tr = downsample_negatives_per_query(tr[tr["query_id"].isin(tq)], max_negatives=p.get("max_negatives_per_query", 50), seed=42 + fi)
        X, y, g, _ = prepare_lgbm_data(f_tr, FEATURE_COLUMNS)
        Xv, _, _, sv = prepare_lgbm_data(tr[tr["query_id"].isin(vq)], FEATURE_COLUMNS)
        m = lgb.LGBMRanker(objective="lambdarank", n_estimators=50, num_leaves=31, learning_rate=p.get("learning_rate", 0.05),
                           min_child_samples=p.get("min_child_samples", 5), subsample=p.get("bagging_fraction", 0.8),
                           subsample_freq=p.get("bagging_freq", 1), colsample_bytree=p.get("feature_fraction", 0.8),
                           random_state=42, n_jobs=4, verbose=-1)
        m.fit(X, y, group=g)
        run = evaluate_predictions_to_run(sv, m.predict(Xv), top_k=100)
        a = eval_current.evaluate_run_per_query(run, {q: pool_qrels[q] for q in vq if q in pool_qrels})
        s5["pool_only_qrels_A2_method"].append(np.mean([x["ndcg_cut_10"] for x in a.values()]))
        b = eval_current.evaluate_run_per_query(run, {q: full_qrels[q] for q in vq})
        s5["full_qrels_all_queries"].append(np.mean([x["ndcg_cut_10"] for x in b.values()]))
    res.update({f"S5_50x31_{k}": v for k, v in s5.items()})
    n_no_gold = sum(1 for q in uq["query_id"] if q not in pool_qrels)
    out = {k: {"mean": round(float(np.mean(v)), 5), "sd_ddof0": round(float(np.std(v)), 5),
               "folds": [round(float(x), 5) for x in v]} for k, v in res.items()}
    out["claimed_A2_dense_cv"] = 0.300346913986014
    out["claimed_A2_S5_cv_50x31"] = 0.3025714207459208
    out["train_queries_with_no_gold_in_union_pool"] = n_no_gold
    out["n_train_queries"] = int(len(uq))
    (OUT / "cv_qrels_diagnostic.json").write_text(json.dumps(out, indent=2))
    ROWS.append({"system": "Dense CV on A2 folds (pool-only qrels)", "seed": "CV", "metric": "ndcg_cut_10",
                 "domain": "mean-of-folds", "claimed": round(out["claimed_A2_dense_cv"], 5),
                 "reproduced": out["pool_only_qrels_A2_method"]["mean"], "reproduced_legacy_eval": None,
                 "abs_delta": round(abs(out["pool_only_qrels_A2_method"]["mean"] - out["claimed_A2_dense_cv"]), 6),
                 "pass": abs(out["pool_only_qrels_A2_method"]["mean"] - out["claimed_A2_dense_cv"]) <= TOL,
                 "source": "outputs/a2/tables/cv_results_proposed.csv (dense_cv_ndcg10)",
                 "note": f"with full train qrels the same folds give {out['full_qrels_all_queries']['mean']}"})
    s5m = out["S5_50x31_pool_only_qrels_A2_method"]["mean"]
    ROWS.append({"system": "S5 CV 50x31 on A2 folds (pool-only qrels)", "seed": "CV", "metric": "ndcg_cut_10",
                 "domain": "mean-of-folds", "claimed": round(out["claimed_A2_S5_cv_50x31"], 5), "reproduced": s5m,
                 "reproduced_legacy_eval": None, "abs_delta": round(abs(s5m - out["claimed_A2_S5_cv_50x31"]), 6),
                 "pass": abs(s5m - out["claimed_A2_S5_cv_50x31"]) <= 1e-3,
                 "source": "outputs/a2/tables/cv_results_proposed.csv (row 50,31); retrained, tol 1e-3 (LightGBM, user rule)",
                 "note": f"with full train qrels the same folds give {out['S5_50x31_full_qrels_all_queries']['mean']}"})


# ── 7. pre-existing A3 runs (audit) ───────────────────────────────────────────
def check_existing_a3(dev_q):
    t = pd.read_csv(ROOT / "outputs" / "a3" / "tables" / "main_results_a3.csv")
    R = ROOT / "outputs" / "a3" / "runs"
    spec = {
        "BM25-Clean (noHTML+SW)": [str(R / "bm25_clean_{dom}_dev.run")],
        "Frozen Dense-512 (bge-small)": [str(R / "dense512_{dom}_dev.run")],
        "RRF-Clean512 (BM25-Clean + Dense-512)": [str(R / "rrf_clean512_{dom}_dev.run")],
        "CE (MiniLM-L-6-v2) top-20": [str(R / "ce_minilm_k20_dev.run")],
        "CE (MiniLM-L-6-v2) top-30": [str(R / "ce_minilm_k30_dev.run")],
        "CE (MiniLM-L-6-v2) top-50": [str(R / "ce_minilm_k50_dev.run")],
        "CE (bge-reranker-base) top-20": [str(R / "ce_bge_reranker_k20_dev.run")],
        "CE (bge-reranker-base) top-30": [str(R / "ce_bge_reranker_k30_dev.run")],
        "CE (bge-reranker-base) top-50": [str(R / "ce_bge_reranker_k50_dev.run")],
        "Classical LGBM (BM25-Clean@50)": [str(R / f"classical_bm25clean_seed{s}.run") for s in SEEDS],
        "Proposed-A3 Full (5-group LambdaRank)": [str(R / f"final_proposed_a3_seed{s}.run") for s in SEEDS],
        "Fine-Tuned BGE (Temporal Hard Negs)": [str(R / f"ft_bge_hard_neg_seed{s}_{{dom}}_dev.run") for s in [42, 43, 44]],
        "Fine-Tuned BGE (Random Neg Control)": [str(R / f"ft_bge_random_neg_seed{s}_{{dom}}_dev.run") for s in [42, 43, 44]],
    }
    for system, pats in spec.items():
        row = t[t["system"] == system]
        if row.empty:
            continue
        row = row.iloc[0]
        aggs = []
        for p in pats:
            run = read_domain_runs(p) if "{dom}" in p else read_trec_run(Path(p))
            aggs.append(score(run, dev_q, "current")[1])
        for dom in DOMAINS + ["macro"]:
            col = "macro_ndcg10_mean" if dom == "macro" else f"{dom}_ndcg10"
            claimed = float(row[col])
            vals = [a["macro"]["ndcg_cut_10"] if dom == "macro" else a["per_domain"][dom]["ndcg_cut_10"] for a in aggs]
            rep = float(np.mean(vals))
            d = abs(round(rep, 4) - claimed)
            ROWS.append({"system": f"[existing A3] {system}", "seed": f"{len(pats)} run(s) mean",
                         "metric": "ndcg_cut_10", "domain": dom, "claimed": claimed, "reproduced": round(rep, 5),
                         "reproduced_legacy_eval": None, "abs_delta": round(d, 6), "pass": bool(d <= TOL),
                         "source": "outputs/a3/runs/* vs outputs/a3/tables/main_results_a3.csv (4 dp)",
                         "note": "claimed values rounded to 4 dp; compared after rounding"})


def check_existing_a3_6dom():
    doms6 = ["quant", "law", "workplace", "iota", "cardano", "monero"]
    q6 = qrels_all("dev", doms6)
    t = pd.read_csv(ROOT / "outputs" / "a3" / "tables" / "scale_6domains.csv")
    R = ROOT / "outputs" / "a3" / "runs_6domains"
    spec = {"Frozen Dense-512 (bge-small)": "dense512_{dom}_dev.run",
            "CE (MiniLM-L-6-v2) top-20": "ce_minilm_k20_{dom}_dev.run",
            "CE (MiniLM-L-6-v2) top-30": "ce_minilm_k30_{dom}_dev.run",
            "CE (bge-reranker-base) top-20": "ce_bge_k20_{dom}_dev.run",
            "CE (bge-reranker-base) top-30": "ce_bge_k30_{dom}_dev.run"}
    for system, pat in spec.items():
        run = read_domain_runs(str(R / pat), doms6)
        _, a = score(run, q6, "current")
        claimed = float(t[t["system"] == system].iloc[0]["macro_ndcg10"])
        rep = a["macro"]["ndcg_cut_10"]
        d = abs(round(rep, 4) - claimed)
        ROWS.append({"system": f"[existing A3, 6-domain] {system}", "seed": "deterministic",
                     "metric": "ndcg_cut_10", "domain": "macro6", "claimed": claimed, "reproduced": round(rep, 5),
                     "reproduced_legacy_eval": None, "abs_delta": round(d, 6), "pass": bool(d <= TOL),
                     "source": "outputs/a3/runs_6domains/* vs outputs/a3/tables/scale_6domains.csv (4 dp)",
                     "note": "; ".join(f"{k}={v['ndcg_cut_10']:.4f}" for k, v in a["per_domain"].items())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun-bm25", action="store_true", help="re-run starter_kit BM25 from scratch (~minutes)")
    ap.add_argument("--only", nargs="*", default=None, help="run only these step names (debugging)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    EVALS["legacy"] = load_legacy_eval()
    dev_q, train_q = qrels_all("dev"), qrels_all("train")

    steps = [("baselines", lambda: check_baselines(dev_q))]
    if args.rerun_bm25:
        steps.append(("bm25_rerun", lambda: rerun_starter_bm25(dev_q)))
    steps += [("recall_ceilings", check_recall_ceilings),
              ("rerankers", lambda: check_rerankers(dev_q)),
              ("cv_qrels_diagnostic", lambda: cv_qrels_diagnostic(train_q)),
              ("existing_a3", lambda: check_existing_a3(dev_q)),
              ("existing_a3_6dom", check_existing_a3_6dom)]
    if args.only:
        steps = [s for s in steps if s[0] in args.only]
    for name, fn in steps:
        t0 = time.time()
        try:
            fn()
            print(f"[ok] {name} ({time.time()-t0:.1f}s)")
        except Exception as e:  # keep going; record failure
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")
            ROWS.append({"system": name, "seed": None, "metric": None, "domain": None, "claimed": None,
                         "reproduced": None, "reproduced_legacy_eval": None, "abs_delta": None, "pass": False,
                         "source": "", "note": f"step raised {type(e).__name__}: {e}"})
    df = pd.DataFrame(ROWS)
    df.to_csv(OUT / "repro_check.csv", index=False)
    chk = df[df["pass"].notna()]
    print(f"\nrows={len(df)}  checked={len(chk)}  pass={int(chk['pass'].sum())}  fail={int((~chk['pass'].astype(bool)).sum())}")
    print(df[df["pass"] == False][["system", "seed", "metric", "domain", "claimed", "reproduced", "abs_delta"]].to_string())  # noqa: E712


if __name__ == "__main__":
    main()
