"""
demo/build_demo_data.py
Builds a compact, self-contained JSON bundle (demo/data/dev_demo_bundle.json)
for all 32 RETECO dev queries (quant, law, workplace) so demo/app.py can run
live LightGBM checkpoint inference + SHAP attribution with zero external APIs
or large corpus files required at runtime.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import spacy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_qrels, load_queries_1a
from src.a3.temporal_decomposition import clean_html, parse_temporal_query

DOMAINS = ["quant", "law", "workplace"]

FAILURE_MAP = {
    "102419_841": "lexical_semantic_gap",
    "103373_837": "lexical_semantic_gap",
    "101678_842": "partial_gold",
    "70097_1088": "temporal_mismatch",
    "74929_1079": "pool_miss",
    "75646_1077": "pool_miss",
    "77873_1071": "pool_miss",
    "78710_1068": "pool_miss",
    "79564_1066": "pool_miss",
    "83939_1059": "lexical_semantic_gap",
    "168198_1227": "pool_miss",
    "171543_1222": "pool_miss",
    "181803_1211": "pool_miss",
    "200148_1194": "lexical_semantic_gap",
}


def snippet(text: str, limit: int = 380) -> str:
    clean = " ".join(clean_html(text).split())
    return clean if len(clean) <= limit else clean[:limit].rstrip() + "..."


def main() -> None:
    data_root = ROOT / "data" / "raw" / "track1_tempo"
    feat_df = pd.read_parquet(ROOT / "data" / "processed" / "a3" / "features_proposed_a3_full_dev.parquet")
    pq_df = pd.read_parquet(ROOT / "outputs" / "a3" / "predictions" / "per_query_scores_a3.parquet")
    meta = json.loads((ROOT / "outputs" / "a3" / "checkpoints" / "final_proposed_a3_meta.json").read_text(encoding="utf-8"))
    features = meta["features"]

    # Sort exactly like run_final_suite.py
    feat_df = feat_df.sort_values(by=["domain", "query_id", "doc_id"]).reset_index(drop=True)

    prop_scores = pq_df[
        (pq_df["system"] == "Proposed-A3 Full (5-group LambdaRank)") & (pq_df["seed"] == "42")
    ].set_index(["domain", "qid"])["ndcg_cut_10"].to_dict()
    dense_scores = pq_df[
        pq_df["system"] == "Frozen Dense-512 (bge-small)"
    ].set_index(["domain", "qid"])["ndcg_cut_10"].to_dict()

    nlp = spacy.load("en_core_web_sm")
    needed_docs = set(feat_df["doc_id"].astype(str))

    doc_snippets = {}
    q_texts = {}
    qrels_map = {}

    for dom in DOMAINS:
        d_dir = data_root / dom
        for q in load_queries_1a(d_dir, "dev"):
            q_texts[str(q["id"])] = " ".join(clean_html(q["query"]).split())
        qrels_map.update({
            str(k): (sorted(list(v.keys())) if isinstance(v, dict) else sorted(list(v)))
            for k, v in load_qrels(d_dir, "dev").items()
        })
        doc_ids, doc_texts = load_corpus(d_dir)
        for did, txt in zip(doc_ids, doc_texts):
            if str(did) in needed_docs:
                doc_snippets[str(did)] = snippet(txt)

    queries_out = []
    for (dom, qid), grp in feat_df.groupby(["domain", "query_id"], sort=False):
        qid_s = str(qid)
        q_raw = q_texts[qid_s]
        tp = parse_temporal_query(q_raw, nlp=nlp)
        gold_ids = qrels_map.get(qid_s, [])
        p_ndcg = float(prop_scores.get((dom, qid_s), 0.0))
        d_ndcg = float(dense_scores.get((dom, qid_s), 0.0))

        cands = []
        for _, row in grp.iterrows():
            did = str(row["doc_id"])
            cands.append({
                "doc_id": did,
                "label": int(row["label"]),
                "dense_rank": int(row["dense_rank"]),
                "dense_score": round(float(row["dense_score"]), 5),
                "snippet": doc_snippets.get(did, ""),
                "features": [float(row[f]) for f in features],
            })

        queries_out.append({
            "domain": dom,
            "query_id": qid_s,
            "query_text": q_raw,
            "gold_ids": gold_ids,
            "gold_count": len(gold_ids),
            "dense_ndcg10": round(d_ndcg, 4),
            "prop_seed42_ndcg10": round(p_ndcg, 4),
            "delta_ndcg10": round(p_ndcg - d_ndcg, 4),
            "category": FAILURE_MAP.get(qid_s, "success"),
            "temporal_parse": {
                "constraint_type": tp.get("constraint_type", "none"),
                "has_constraint": bool(tp.get("has_constraint", False)),
                "has_year_bound": bool(tp.get("has_year_bound", False)),
                "year_min": tp.get("year_min"),
                "year_max": tp.get("year_max"),
                "explicit_years": tp.get("explicit_years", []),
                "temporal_cues": tp.get("temporal_cues", []),
            },
            "candidates": cands,
        })

    out_path = ROOT / "demo" / "data" / "dev_demo_bundle.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "features": features,
        "queries": queries_out,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved {len(queries_out)} queries to {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
