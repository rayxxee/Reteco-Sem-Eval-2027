"""
src/a3/dev_eval.py
THE single A3 dev evaluation (PROTOCOL_A3.md §3): Proposed (final), non-chosen candidates C1-C4,
comparison systems S1-S5, E1, and prior-team runs. Results are reported as-is.

    python -m src.a3.dev_eval

Outputs (outputs/a3/dev/):
  runs/<system>[_s<seed>].trec   validated TREC runs written by this harness (top 100)
  per_query.csv                  system, seed, query_id, domain, ndcg10, r10, map10, mrr, r100
  systems.csv                    system metadata (group, provenance, seeded/deterministic)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.a2.features_a2 import FEATURE_COLUMNS
from src.a2.rerank_a2 import evaluate_predictions_to_run
from src.a3 import candidates as C
from src.a3 import cv_corrected as cv
from src.a3 import metrics
from src.a3.core import DATA, DOMAINS, PROC_A2, ROOT, SEEDS
from src.data_utils import load_corpus, load_queries_1a

DEV = ROOT / "outputs" / "a3" / "dev"
RUNS = DEV / "runs"
SEL = ROOT / "outputs" / "a3" / "selection" / "selection.json"
PRIOR = "Prior-team-A3 (re-scored); not regenerable locally"
PRIOR_DI = PRIOR + "; possibly dev-informed"


def _neg(v):
    return None if v is None or str(v) == "all" else int(v)


def load_dev_pool(with_ce=True) -> pd.DataFrame:
    dv = pd.read_parquet(PROC_A2 / "features_dev.parquet")
    dv["query_id"] = dv["query_id"].astype(str)
    dv["doc_id"] = dv["doc_id"].astype(str)
    return C.attach_ce(dv, "dev") if with_ce else dv


def load_train_pool(with_ce=True) -> pd.DataFrame:
    tr = cv.load_pool("train")
    return C.attach_ce(tr, "train") if with_ce else tr


def read_runs(paths) -> dict:
    run = {}
    for p in paths:
        r = metrics.read_trec_run(p)
        overlap = set(r) & set(run)
        assert not overlap, f"duplicate qids across files: {list(overlap)[:3]}"
        run.update(r)
    return run


# ── systems ──────────────────────────────────────────────────────────────────
def proposed_scores(dv: pd.DataFrame, cfg: dict) -> np.ndarray:
    return C.mix(dv, cfg["alpha"], dv[f"ce_{cfg['ce_model']}"].to_numpy())


def trained_predictions(kind: str, cfg: dict, tr: pd.DataFrame, dv: pd.DataFrame, seed: int) -> np.ndarray:
    g = {"n_estimators": int(cfg["n_estimators"]), "num_leaves": int(cfg["num_leaves"]),
         "max_negatives": _neg(cfg.get("max_negatives"))}
    cv.assert_train_only(tr, what=f"{kind} training frame")
    if kind in ("C1", "C3", "S5h"):
        m = C._system(g)
    elif kind == "C2":
        m = C._system(g, init_scale=float(cfg["init_lambda"]))
    elif kind == "C4":
        m = C._system_feats(g, FEATURE_COLUMNS + C.ce_cols(C.C4_SETS[cfg["ce_set"]]))
    p = m.fit(tr, seed=seed, fold=0).predict(dv)   # fold=0 -> downsampling seed = seed (as A2)
    return C.mix(dv, float(cfg["alpha"]), p) if kind == "C3" else p


def e1_run(dv: pd.DataFrame, model: str) -> dict:
    """E1: rerank the Dense-256 top-100 (in_dense rows of the union pool) by the raw cross-encoder logit."""
    d = dv[dv["in_dense"] == 1]
    return evaluate_predictions_to_run(d, d[f"ce_{model}"].to_numpy(), top_k=100)


def s1_runs(seed=None, variant="random") -> dict:
    """A2 trivial_baselines.py logic: corpus-wide random top-100 (per-domain RandomState(seed)) or length priors."""
    run = {}
    for dom in DOMAINS:
        ids, texts = load_corpus(DATA / dom)
        ids = np.array(ids)
        qs = load_queries_1a(DATA / dom, "dev")
        if variant == "random":
            rng = np.random.RandomState(seed)
            for q in qs:
                perm = rng.permutation(len(ids))[:100]
                run[str(q["id"])] = [(str(d), float(100 - r)) for r, d in enumerate(ids[perm], start=1)]
        else:
            lens = [(d, len(t.split())) for d, t in zip(ids, texts)]
            key = (lambda x: (x[1], x[0])) if variant == "shortest" else (lambda x: (-x[1], x[0]))
            top = sorted(lens, key=key)[:100]
            for q in qs:
                run[str(q["id"])] = [(str(d), float(100 - r)) for r, (d, _) in enumerate(top, start=1)]
    return run


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    sel = json.loads(SEL.read_text(encoding="utf-8"))
    assert sel["status"] == "FROZEN" and sel["chosen"] == "C5", "selection must be frozen before the dev run"
    qrels = metrics.load_qrels_split("dev")
    dev_q = {q for d in qrels.values() for q in d}
    dv, tr = load_dev_pool(), load_train_pool()
    assert not set(tr.query_id) & set(dv.query_id)
    rows, meta = [], []

    def add(system, run, group, provenance, seed=None, write=True, k=100):
        if write:
            p = RUNS / (f"{system}" + (f"_s{seed}" if seed is not None else "") + ".trec")
            metrics.write_run(p, run, run_id=system, k=k, expected_qids=dev_q)
        pq = metrics.evaluate(run, qrels).assign(system=system, seed=seed if seed is not None else -1)
        rows.append(pq)
        if not any(m["system"] == system for m in meta):
            meta.append({"system": system, "group": group, "provenance": provenance})
        mac = metrics.macro(pq)["macro"]["ndcg10"]
        print(f"{system:28s} seed={seed}: nDCG@10 macro {mac:.4f}", flush=True)

    # Proposed (final)
    pc = sel["chosen_config"]
    add("proposed_final", evaluate_predictions_to_run(dv, proposed_scores(dv, pc), top_k=100), "proposed",
        "this work; deterministic; frozen at b7e9f0c")
    # Non-chosen candidates C1-C4 (configs from the frozen selection table)
    cand = pd.read_csv(ROOT / "outputs/a3/selection/selection_table.csv").set_index("candidate")
    for c in ("C1", "C2", "C3", "C4"):
        cfg = json.loads(cand.loc[c, "config"])
        for s in SEEDS:
            add(c, evaluate_predictions_to_run(dv, trained_predictions(c, cfg, tr, dv, s), top_k=100),
                "candidate", "this work; non-chosen candidate", seed=s)
    # S5 retrained in the A3 harness (A2 config 50x31x50) - reference for the A2-design ablations
    for s in SEEDS:
        add("S5_harness", evaluate_predictions_to_run(
            dv, trained_predictions("S5h", {"n_estimators": 50, "num_leaves": 31, "max_negatives": 50}, tr, dv, s),
            top_k=100), "comparison", "A2 configuration retrained in the A3 harness", seed=s)
    # E1 zero-shot cross-encoders
    for m in C.CE_MODELS:
        add(f"E1_{m}", e1_run(dv, m), "comparison", "this work; zero-shot CE over Dense-256 top-100; deterministic")
    # S1 trivial baselines
    for s in SEEDS:
        add("S1_random", s1_runs(s, "random"), "comparison", "A2 trivial baseline logic, re-run", seed=s)
    for v in ("shortest", "longest"):
        add(f"S1_len_{v}", s1_runs(variant=v), "comparison", "A2 trivial baseline logic, re-run; deterministic")
    # Saved runs: A1 / A2
    R = ROOT / "outputs"
    add("BM25", read_runs([R / f"runs/bm25_official_{d}_dev.trec" for d in DOMAINS]), "comparison",
        "A1 saved run (starter-kit BM25); deterministic", write=False)
    add("TFIDF", read_runs([R / f"runs/tfidf_{d}_dev.trec" for d in DOMAINS]), "comparison",
        "A1 saved run; deterministic", write=False)
    add("Dense256", read_runs([R / f"runs/dense_{d}_dev.trec" for d in DOMAINS]), "comparison",
        "A1 saved run (frozen bge-small, 256 tokens); deterministic", write=False)
    for s in SEEDS:
        add("S3", read_runs([R / f"a2/runs/classical_seed{s}.run"]), "comparison", "A2 saved runs", seed=s, write=False)
        add("S5", read_runs([R / f"a2/runs/proposed_seed{s}.run"]), "comparison", "A2 saved runs (as published)",
            seed=s, write=False)
    # Prior-team-A3 runs
    P = R / "a3" / "runs"
    add("Dense512", read_runs([P / f"dense512_{d}_dev.run" for d in DOMAINS]), "prior", PRIOR, write=False)
    add("BM25_clean", read_runs([P / f"bm25_clean_{d}_dev.run" for d in DOMAINS]), "prior", PRIOR, write=False)
    add("CE_MiniLM_k20_prior", read_runs([P / "ce_minilm_k20_dev.run"]), "prior", PRIOR_DI + " (k=20 is the dev-best depth, AUDIT X5)", write=False)
    add("CE_BGE_k20_prior", read_runs([P / "ce_bge_reranker_k20_dev.run"]), "prior", PRIOR_DI + " (k=20, AUDIT X5)", write=False)
    for s in SEEDS:
        files = [P / f"ft_bge_hard_neg_seed{s}_{d}_dev.run" for d in DOMAINS]
        if all(f.exists() for f in files):
            add("FT_BGE_hardneg", read_runs(files), "prior", PRIOR + "; fine-tuned dense (prior work)", seed=s, write=False)
    for s in SEEDS:
        add("PriorTeamA3_system", read_runs([P / f"final_proposed_a3_seed{s}.run"]), "prior", PRIOR_DI,
            seed=s, write=False)

    pq = pd.concat(rows, ignore_index=True)
    pq.to_csv(DEV / "per_query.csv", index=False)
    pd.DataFrame(meta).to_csv(DEV / "systems.csv", index=False)
    print(f"wrote {len(pq)} per-query rows for {len(meta)} systems")


if __name__ == "__main__":
    main()
