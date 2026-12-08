"""
demo/a3h/build_bundle.py
Builds demo/a3h/data/bundle.json for the A3 (hybrid) Streamlit demo from local artefacts only:
dev union pool (features + cached cross-encoder scores), saved dev runs, official qrels, dev per-query metrics.

The bundle contains NO document text (the corpus is not redistributed). Query text (Stack Exchange, CC BY-SA 4.0)
is included with attribution. S5 is retrained at seed 42 in the A3 harness; the builder checks that its per-query
nDCG@10 equals the published A2 seed-42 run before using it (for the SHAP explanations).

    python demo/a3h/build_bundle.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.a2.features_a2 import FEATURE_COLUMNS  # noqa: E402
from src.a3 import candidates as C  # noqa: E402
from src.a3 import metrics  # noqa: E402
from src.a3.core import DATA, DOMAINS  # noqa: E402
from src.a3.dev_eval import load_dev_pool, load_train_pool, read_runs  # noqa: E402
from src.data_utils import load_queries_1a  # noqa: E402

OUT = Path(__file__).resolve().parent / "data" / "bundle.json"
S5_CFG = {"n_estimators": 50, "num_leaves": 31, "max_negatives": 50}
ALPHA = json.loads((ROOT / "outputs/a3/selection/selection.json").read_text(encoding="utf-8"))["chosen_config"]["alpha"]
CURATED = {  # chosen from outputs/a3/hybrid/error_analysis_a3h.md
    "83939_1059": "success: Proposed (final) fixes a Dense-256 ranking failure (quant)",
    "194500_1197": "success: Proposed (final) fixes a Dense-256 ranking failure (workplace)",
    "102997_839": "mixed: best gold moves to rank 1 but a second gold drops (law)",
    "79564_1066": "failure: top false positive looks relevant (possible missing judgment; rated relevant in the manual error analysis)",
    "78710_1068": "failure: same-thread documents fill the top ranks (quant)",
    "77873_1071": "failure: vocabulary gap (gold uses 'time-weighted return'; the question does not)",
}


def top10(run: dict, q: str):
    return sorted(run.get(q, []), key=lambda x: -x[1])[:10]


def main():
    tr, dv = load_train_pool(), load_dev_pool()
    dv = dv.reset_index(drop=True)
    qrels = metrics.load_qrels_split("dev")
    gold = {q: g for d in DOMAINS for q, g in qrels[d].items()}
    qtext = {r["id"]: r["query"] for d in DOMAINS for r in load_queries_1a(DATA / d, "dev")}

    # S5 (seed 42) retrained in the harness + exact TreeSHAP
    m = C._system(S5_CFG).fit(tr, seed=42, fold=0)
    dv["s5"] = m.predict(dv)
    contrib = m.model.booster_.predict(dv[FEATURE_COLUMNS].to_numpy(dtype=np.float32), pred_contrib=True)
    s5_run = {q: list(zip(g.doc_id, g.s5)) for q, g in dv.groupby("query_id")}
    pq_h = metrics.evaluate(s5_run, qrels).set_index("query_id").ndcg10
    pub = metrics.evaluate(read_runs([ROOT / "outputs/a2/runs/proposed_seed42.run"]), qrels).set_index("query_id").ndcg10
    max_diff = float((pq_h - pub.reindex(pq_h.index)).abs().max())
    assert max_diff < 1e-6, f"retrained S5 differs from the published seed-42 run (max |diff| {max_diff})"

    # Proposed (final) decomposition
    dv["dense_term"] = ALPHA * dv["dense_score_norm"]
    dv["ce_term"] = (1 - ALPHA) * C.qnorm(dv, dv["ce_minilm"].to_numpy())
    dv["proposed"] = dv["dense_term"] + dv["ce_term"]
    runs = {"BM25": read_runs([ROOT / f"outputs/runs/bm25_official_{d}_dev.trec" for d in DOMAINS]),
            "Dense-256": read_runs([ROOT / f"outputs/runs/dense_{d}_dev.trec" for d in DOMAINS]),
            "S5 (A2 LambdaRank, seed 42)": s5_run,
            "Proposed (final)": metrics.read_trec_run(ROOT / "outputs/a3/dev/runs/proposed_final.trec")}
    # consistency: the bundle's Proposed scores must reproduce the committed run's scores (ties may be ordered
    # differently, so compare per document; the display uses the committed run's order)
    for q, g in dv.groupby("query_id"):
        ours = g.set_index("doc_id")["proposed"]
        for d, s in top10(runs["Proposed (final)"], q):
            assert abs(ours[d] - s) < 1e-5, f"Proposed score mismatch for {q} {d}: {ours[d]} vs {s}"

    pqm = pd.read_csv(ROOT / "outputs/a3/dev/per_query.csv", dtype={"query_id": str})
    sysmap = {"BM25": ("BM25", -1), "Dense-256": ("Dense256", -1), "Proposed (final)": ("proposed_final", -1)}
    queries = []
    for q, g in dv.groupby("query_id"):
        g = g.set_index("doc_id")
        sys_out, shown = {}, set()
        for name, run in runs.items():
            t = top10(run, q)
            shown |= {d for d, _ in t}
            if name in sysmap:
                s, seed = sysmap[name]
                r = pqm[(pqm.system == s) & (pqm.query_id == q)].iloc[0]
                met = {"ndcg10": float(r.ndcg10), "r10": float(r.r10), "mrr": float(r.mrr)}
            else:
                one = metrics.evaluate({q: run[q]}, {g["domain"].iloc[0]: {q: gold[q]}}).iloc[0]
                met = {"ndcg10": float(one.ndcg10), "r10": float(one.r10), "mrr": float(one.mrr)}
            sys_out[name] = {"top10": [[d, round(float(s), 5)] for d, s in t], "metrics": met}
        docs = {}
        for d in sorted((shown | set(gold[q])) & set(g.index)):
            row = g.loc[d]
            i = int(dv.index[(dv.query_id == q) & (dv.doc_id == d)][0])
            shap = {f: round(float(c), 5) for f, c in zip(FEATURE_COLUMNS, contrib[i, :-1])}
            docs[d] = {"gold": d in gold[q], "bm25_rank": int(row.bm25_rank) if row.bm25_rank <= 100 else None,  # 101 = sentinel: not in BM25@100
                       "dense_rank": int(row.dense_rank) if row.in_dense else None,
                       "features": {f: round(float(row[f]), 5) for f in FEATURE_COLUMNS},
                       "s5_shap": shap, "s5_shap_base": round(float(contrib[i, -1]), 5),
                       "proposed": {"dense_term": round(float(row.dense_term), 5), "ce_term": round(float(row.ce_term), 5),
                                    "score": round(float(row.proposed), 5), "ce_logit": round(float(row.ce_minilm), 4)}}
        queries.append({"query_id": q, "domain": g["domain"].iloc[0], "text": qtext[q], "gold": sorted(gold[q]),
                        "gold_in_pool": sorted(set(gold[q]) & set(g.index)), "pool_size": int(len(g)),
                        "pool_from_bm25": int((g.bm25_rank <= 100).sum()), "pool_from_dense": int(g.in_dense.sum()),
                        "systems": sys_out, "docs": docs, "curated": CURATED.get(q)})
    bundle = {"note": "A3 (hybrid) demo bundle; generated by demo/a3h/build_bundle.py. No document text. Query text: "
                      "Stack Exchange via TEMPO/RETECO, CC BY-SA 4.0.",
              "alpha": ALPHA, "s5_config": S5_CFG, "s5_check_max_abs_diff_vs_published": max_diff,
              "feature_columns": FEATURE_COLUMNS, "queries": queries}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(queries)} queries, {OUT.stat().st_size / 1e6:.2f} MB, S5 check max|diff| {max_diff}")


if __name__ == "__main__":
    main()
