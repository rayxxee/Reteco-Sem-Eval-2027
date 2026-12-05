"""
src/a3/bm25_clean.py
Implements BM25-Clean (HTML-stripped, English stopwords, Okapi k1=1.2, b=0.75)
and re-runs affected baselines, candidate pools, and Classical LightGBM (BM25-Clean@50)
under outputs/a3/ and data/processed/a3/ while keeping outputs/a2/ untouched.

Outputs:
  outputs/a3/runs/bm25_clean_{domain}_{split}.run
  outputs/a3/runs/dense512_{domain}_{split}.run
  outputs/a3/runs/rrf_clean_{domain}_dev.run
  outputs/a3/runs/rrf_clean512_{domain}_dev.run
  outputs/a3/runs/classical_bm25clean_seed{42..46}.run
  outputs/a3/checkpoints/classical_bm25clean_seed{42..46}.txt
  data/processed/a3/candidates_clean256_{train,dev}.parquet
  data/processed/a3/candidates_clean512_{train,dev}.parquet
  outputs/a3/tables/candidate_recall_bm25_clean.csv
  outputs/a3/tables/bm25_sanity_reruns.csv
  outputs/a3/deviations.md
  Appends re-run summary to outputs/a3/bm25_sanity.md
"""
import gc
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_queries_1a, load_qrels
from src.a2.eval_utils import (
    METRICS,
    aggregate_scores,
    evaluate_run_per_query,
    read_trec_run,
    validate_run_file,
    write_trec_run,
)
from src.a2.features_a2 import CorpusTFIDF, extract_features_for_candidates
from src.a2.rerank_a2 import evaluate_predictions_to_run, evaluate_system_on_dev
from src.a3.experiment_logger import evaluate_run_a3, log_experiment_run

DOMAINS = ["quant", "law", "workplace"]
SEEDS = [42, 43, 44, 45, 46]
HTML_TAG_RE = re.compile(r"<[^>]+>")


def strip_html(text: str) -> str:
    return HTML_TAG_RE.sub(" ", text or "")


def compute_bm25_clean_runs(
    doc_ids: List[str],
    doc_texts: List[str],
    queries_by_split: Dict[str, List[dict]],
    k1: float = 1.2,
    b: float = 0.75,
    top_k: int = 100,
) -> Dict[str, Dict[str, List[Tuple[str, float]]]]:
    """Build sparse BM25-Clean index once per domain and retrieve top-k for train & dev."""
    cleaned_docs = [strip_html(t) for t in doc_texts]
    cv = CountVectorizer(token_pattern=r"[A-Za-z0-9]+", lowercase=True, stop_words="english")
    X = cv.fit_transform(cleaned_docs).tocsr().astype(np.float32)

    N = X.shape[0]
    dl = np.asarray(X.sum(axis=1)).ravel()
    avgdl = float(dl.mean()) if N else 1.0
    df = np.bincount(X.indices, minlength=X.shape[1]).astype(np.float64)
    idf = np.log(1.0 + (N - df + 0.5) / (df + 0.5))

    X_bm = X.copy().tocoo()
    denom = X_bm.data + k1 * (1.0 - b + b * dl[X_bm.row] / avgdl)
    X_bm.data = ((X_bm.data * (k1 + 1.0)) / denom * idf[X_bm.col]).astype(np.float32)
    X_csr = X_bm.tocsr()

    runs_by_split: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
    for split, q_list in queries_by_split.items():
        cleaned_qs = [strip_html(q["query"]) for q in q_list]
        Q = cv.transform(cleaned_qs).tocsr().astype(np.float32)
        scores_mat = (Q @ X_csr.T).toarray()
        run: Dict[str, List[Tuple[str, float]]] = {}
        for i, q in enumerate(q_list):
            sc = scores_mat[i]
            k = min(top_k, len(doc_ids))
            top_idx = np.argpartition(sc, -k)[-k:]
            top_pairs = sorted(
                [(doc_ids[j], float(sc[j])) for j in top_idx],
                key=lambda x: (-x[1], x[0]),
            )
            run[q["id"]] = top_pairs
        runs_by_split[split] = run

    return runs_by_split


def compute_dense512_runs(
    domain: str,
    splits: List[str],
    colab_dir: Path,
    top_k: int = 100,
) -> Dict[str, Dict[str, List[Tuple[str, float]]]]:
    """Load precomputed 512-token Colab embeddings and return top-k cosine runs."""
    doc_ids = [str(x) for x in json.loads((colab_dir / f"doc_ids_{domain}.json").read_text(encoding="utf-8"))]
    d_embs = np.load(colab_dir / f"emb_docs_{domain}_len512.npy").astype(np.float32)
    d_norm = d_embs / (np.linalg.norm(d_embs, axis=1, keepdims=True) + 1e-10)

    runs_by_split: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
    for split in splits:
        q_ids = [str(x) for x in json.loads((colab_dir / f"query_ids_{domain}_{split}.json").read_text(encoding="utf-8"))]
        q_embs = np.load(colab_dir / f"emb_q_{domain}_{split}_prefix_len512.npy").astype(np.float32)
        q_norm = q_embs / (np.linalg.norm(q_embs, axis=1, keepdims=True) + 1e-10)
        sims = q_norm @ d_norm.T

        run: Dict[str, List[Tuple[str, float]]] = {}
        for i, qid in enumerate(q_ids):
            sc = sims[i]
            k = min(top_k, len(doc_ids))
            top_idx = np.argpartition(sc, -k)[-k:]
            top_pairs = sorted(
                [(doc_ids[j], float(sc[j])) for j in top_idx],
                key=lambda x: (-x[1], x[0]),
            )
            run[qid] = top_pairs
        runs_by_split[split] = run

    return runs_by_split


def rrf_fuse(
    run_a: Dict[str, List[Tuple[str, float]]],
    run_b: Dict[str, List[Tuple[str, float]]],
    qids: List[str],
    k_rrf: int = 60,
    top_k: int = 100,
) -> Dict[str, List[Tuple[str, float]]]:
    ranks_a = {qid: {d: r for r, (d, _) in enumerate(run_a.get(qid, []), start=1)} for qid in qids}
    ranks_b = {qid: {d: r for r, (d, _) in enumerate(run_b.get(qid, []), start=1)} for qid in qids}
    out: Dict[str, List[Tuple[str, float]]] = {}
    for qid in qids:
        cands = set(ranks_a[qid].keys()) | set(ranks_b[qid].keys())
        scored = []
        for d in cands:
            s = 0.0
            if d in ranks_a[qid]:
                s += 1.0 / (k_rrf + ranks_a[qid][d])
            if d in ranks_b[qid]:
                s += 1.0 / (k_rrf + ranks_b[qid][d])
            scored.append((d, s))
        scored.sort(key=lambda x: (-x[1], x[0]))
        out[qid] = scored[:top_k]
    return out


def build_pool_rows_for_domain(
    domain: str,
    qrels: Dict[str, set],
    bm25_runs: Dict[str, List[Tuple[str, float]]],
    dense_runs: Dict[str, List[Tuple[str, float]]],
) -> Tuple[List[dict], dict]:
    expected_qids = sorted(qrels.keys())
    total_gold = sum(len(docs) for docs in qrels.values())
    pool_sizes, r_b50, r_d100, r_union = [], [], [], []
    rows = []

    for qid in expected_qids:
        b_items = bm25_runs.get(qid, [])[:100]
        d_items = dense_runs.get(qid, [])[:100]
        b_map = {doc: (float(sc), idx) for idx, (doc, sc) in enumerate(b_items, start=1)}
        d_map = {doc: (float(sc), idx) for idx, (doc, sc) in enumerate(d_items, start=1)}

        min_b = min((sc for _, sc in b_items), default=0.0)
        min_d = min((sc for _, sc in d_items), default=0.0)
        union_docs = sorted(set(b_map.keys()) | set(d_map.keys()))
        pool_sizes.append(len(union_docs))

        gold_set = qrels[qid]
        n_gold = len(gold_set)
        b50_docs = {doc for doc, _ in b_items[:50]}
        d100_docs = set(d_map.keys())

        r_b50.append(len(b50_docs & gold_set) / n_gold if n_gold else 0.0)
        r_d100.append(len(d100_docs & gold_set) / n_gold if n_gold else 0.0)
        r_union.append(len(set(union_docs) & gold_set) / n_gold if n_gold else 0.0)

        for doc_id in union_docs:
            in_b = 1 if doc_id in b_map else 0
            in_d = 1 if doc_id in d_map else 0
            b_sc, b_rk = b_map[doc_id] if in_b else (min_b, 101)
            d_sc, d_rk = d_map[doc_id] if in_d else (min_d, 101)
            rows.append({
                "domain": domain,
                "query_id": qid,
                "doc_id": doc_id,
                "bm25_score": float(b_sc),
                "bm25_rank": int(b_rk),
                "dense_score": float(d_sc),
                "dense_rank": int(d_rk),
                "in_bm25": int(in_b),
                "in_dense": int(in_d),
                "label": 1 if doc_id in gold_set else 0,
            })

    summary = {
        "num_queries": len(expected_qids),
        "total_gold_docs": total_gold,
        "pool_size_mean": round(float(np.mean(pool_sizes)), 1),
        "pool_size_min": int(np.min(pool_sizes)),
        "pool_size_max": int(np.max(pool_sizes)),
        "bm25_top50_recall": round(float(np.mean(r_b50)), 4),
        "dense_top100_recall": round(float(np.mean(r_d100)), 4),
        "union_pool_recall": round(float(np.mean(r_union)), 4),
    }
    return rows, summary


def recall_at_100_for_run(run: Dict[str, List[Tuple[str, float]]], qrels: Dict[str, set]) -> float:
    vals = []
    for qid, gold in qrels.items():
        if not gold:
            continue
        top100 = {d for d, _ in run.get(qid, [])[:100]}
        vals.append(len(top100 & gold) / len(gold))
    return float(np.mean(vals)) if vals else 0.0


def log_saved_baseline_runs() -> None:
    """Log saved Prompt 1 baseline runs to outputs/a3/logs/ using experiment_logger."""
    data_root = ROOT / "data" / "raw" / "track1_tempo"
    run_dir = ROOT / "outputs" / "a3" / "runs"
    cfg_path = ROOT / "configs" / "a3" / "base.yaml"
    dev_qrels = {d: load_qrels(data_root / d, "dev") for d in DOMAINS}

    for prefix, sys_name in [
        ("bm25_clean", "BM25-Clean (noHTML+SW, k1=1.2, b=0.75)"),
        ("dense512", "Frozen Dense-512 (bge-small)"),
        ("rrf_clean", "RRF-Clean (BM25-Clean + Dense-256)"),
        ("rrf_clean512", "RRF-Clean512 (BM25-Clean + Dense-512)"),
    ]:
        run_files = [run_dir / f"{prefix}_{d}_dev.run" for d in DOMAINS]
        if not all(p.exists() for p in run_files):
            continue
        runs_by_dom = {d: read_trec_run(run_dir / f"{prefix}_{d}_dev.run") for d in DOMAINS}
        _, agg = evaluate_run_a3(runs_by_dom, dev_qrels)
        log_experiment_run(
            log_id=f"{prefix}_deterministic",
            system_name=sys_name,
            config_path=cfg_path,
            seed="deterministic",
            train_wall_seconds=0.0,
            infer_wall_seconds=0.0,
            metrics=agg,
            run_files=run_files,
            extra={"note": "Logged from saved Prompt 1 baseline runs"},
        )

    for seed in SEEDS:
        rf = run_dir / f"classical_bm25clean_seed{seed}.run"
        if not rf.exists():
            continue
        flat_run = read_trec_run(rf)
        _, agg = evaluate_run_a3(flat_run, dev_qrels)
        log_experiment_run(
            log_id=f"classical_bm25clean_seed{seed}",
            system_name="Classical LGBM (BM25-Clean@50)",
            config_path=ROOT / "configs" / "proposed.yaml",
            seed=seed,
            train_wall_seconds=0.0,
            infer_wall_seconds=0.0,
            metrics=agg,
            run_files=[rf],
            extra={"pool": "bm25_clean_top50"},
        )


def main() -> None:
    t0 = time.time()
    data_root = ROOT / "data" / "raw" / "track1_tempo"
    colab_dir = ROOT / "data" / "processed" / "a2" / "colab"
    proc_a3 = ROOT / "data" / "processed" / "a3"
    out_a3 = ROOT / "outputs" / "a3"
    run_dir = out_a3 / "runs"
    table_dir = out_a3 / "tables"
    ckpt_dir = out_a3 / "checkpoints"

    for d in [proc_a3, run_dir, table_dir, ckpt_dir]:
        d.mkdir(parents=True, exist_ok=True)

    proposed_cfg = yaml.safe_load((ROOT / "configs" / "proposed.yaml").read_text(encoding="utf-8"))
    c_cfg = proposed_cfg["classical_baseline"]
    c_features = c_cfg["features"]

    bm25_clean_dev_scores = {}
    dense256_dev_scores = {}
    dense512_dev_scores = {}
    rrf_clean_dev_scores = {}
    rrf_clean512_dev_scores = {}

    bm25_clean_r100 = {}
    dense256_r100 = {}
    dense512_r100 = {}
    rrf_clean_r100 = {}
    rrf_clean512_r100 = {}

    pool_256_rows = {"train": [], "dev": []}
    pool_512_rows = {"train": [], "dev": []}
    recall_records = []

    domain_corpus_map = {}
    domain_tfidf_map = {}
    domain_queries_map = {}
    dev_qrels_by_domain = {}
    valid_doc_ids_by_domain = {}

    for dom in DOMAINS:
        print(f"\n[BM25-Clean & Pools] Processing {dom.upper()}...")
        d_dir = data_root / dom
        doc_ids, doc_texts = load_corpus(d_dir)
        valid_docs = set(doc_ids)
        valid_doc_ids_by_domain[dom] = valid_docs

        q_train = load_queries_1a(d_dir, "train")
        q_dev = load_queries_1a(d_dir, "dev")
        qrels_train = load_qrels(d_dir, "train")
        qrels_dev = load_qrels(d_dir, "dev")
        dev_qrels_by_domain[dom] = qrels_dev

        domain_queries_map[dom] = {q["id"]: q["query"] for q in q_train + q_dev}
        domain_tfidf_map[dom] = CorpusTFIDF(doc_texts, max_features=15000)

        # 1. BM25-Clean runs (train + dev)
        bm25_clean_runs = compute_bm25_clean_runs(
            doc_ids, doc_texts, {"train": q_train, "dev": q_dev}, k1=1.2, b=0.75, top_k=100
        )
        for split in ["train", "dev"]:
            qrels_sp = qrels_train if split == "train" else qrels_dev
            dest = run_dir / f"bm25_clean_{dom}_{split}.run"
            write_trec_run(dest, bm25_clean_runs[split], run_id=f"bm25_clean_{dom}_{split}", top_k=100)
            v = validate_run_file(dest, expected_qids=set(qrels_sp.keys()), valid_doc_ids=valid_docs)
            assert v["is_valid"], f"Invalid {dest}: {v['errors']}"

        bm25_clean_dev_scores[dom] = evaluate_run_per_query(bm25_clean_runs["dev"], qrels_dev)
        bm25_clean_r100[dom] = recall_at_100_for_run(bm25_clean_runs["dev"], qrels_dev)

        # 2. Load Dense-256 runs (A1/A2 outputs) & compute Dense-512 runs from Colab embeddings
        dense256_runs = {
            split: read_trec_run(ROOT / "outputs" / "runs" / f"dense_{dom}_{split}.trec")
            for split in ["train", "dev"]
        }
        dense256_dev_scores[dom] = evaluate_run_per_query(dense256_runs["dev"], qrels_dev)
        dense256_r100[dom] = recall_at_100_for_run(dense256_runs["dev"], qrels_dev)

        dense512_runs = compute_dense512_runs(dom, ["train", "dev"], colab_dir=colab_dir, top_k=100)
        for split in ["train", "dev"]:
            qrels_sp = qrels_train if split == "train" else qrels_dev
            dest = run_dir / f"dense512_{dom}_{split}.run"
            write_trec_run(dest, dense512_runs[split], run_id=f"dense512_{dom}_{split}", top_k=100)
            v = validate_run_file(dest, expected_qids=set(qrels_sp.keys()), valid_doc_ids=valid_docs)
            assert v["is_valid"], f"Invalid {dest}: {v['errors']}"

        dense512_dev_scores[dom] = evaluate_run_per_query(dense512_runs["dev"], qrels_dev)
        dense512_r100[dom] = recall_at_100_for_run(dense512_runs["dev"], qrels_dev)

        # 3. RRF-Clean & RRF-Clean512 on dev
        dev_qids = sorted(qrels_dev.keys())
        rrf_clean = rrf_fuse(bm25_clean_runs["dev"], dense256_runs["dev"], dev_qids, k_rrf=60, top_k=100)
        rrf_clean_dest = run_dir / f"rrf_clean_{dom}_dev.run"
        write_trec_run(rrf_clean_dest, rrf_clean, run_id=f"rrf_clean_{dom}", top_k=100)
        v = validate_run_file(rrf_clean_dest, expected_qids=set(dev_qids), valid_doc_ids=valid_docs)
        assert v["is_valid"], f"Invalid {rrf_clean_dest}: {v['errors']}"
        rrf_clean_dev_scores[dom] = evaluate_run_per_query(rrf_clean, qrels_dev)
        rrf_clean_r100[dom] = recall_at_100_for_run(rrf_clean, qrels_dev)

        rrf_clean512 = rrf_fuse(bm25_clean_runs["dev"], dense512_runs["dev"], dev_qids, k_rrf=60, top_k=100)
        rrf_clean512_dest = run_dir / f"rrf_clean512_{dom}_dev.run"
        write_trec_run(rrf_clean512_dest, rrf_clean512, run_id=f"rrf_clean512_{dom}", top_k=100)
        v = validate_run_file(rrf_clean512_dest, expected_qids=set(dev_qids), valid_doc_ids=valid_docs)
        assert v["is_valid"], f"Invalid {rrf_clean512_dest}: {v['errors']}"
        rrf_clean512_dev_scores[dom] = evaluate_run_per_query(rrf_clean512, qrels_dev)
        rrf_clean512_r100[dom] = recall_at_100_for_run(rrf_clean512, qrels_dev)

        # 4. Build union candidate pools for train & dev
        needed_docs = set()
        for split in ["train", "dev"]:
            qrels_sp = qrels_train if split == "train" else qrels_dev
            rows256, sum256 = build_pool_rows_for_domain(dom, qrels_sp, bm25_clean_runs[split], dense256_runs[split])
            rows512, sum512 = build_pool_rows_for_domain(dom, qrels_sp, bm25_clean_runs[split], dense512_runs[split])
            pool_256_rows[split].extend(rows256)
            pool_512_rows[split].extend(rows512)
            for r in rows256:
                needed_docs.add(r["doc_id"])
            recall_records.append({
                "split": split,
                "domain": dom,
                "num_queries": sum256["num_queries"],
                "total_gold_docs": sum256["total_gold_docs"],
                "bm25_clean_top50_recall": sum256["bm25_top50_recall"],
                "dense256_top100_recall": sum256["dense_top100_recall"],
                "union_clean256_recall": sum256["union_pool_recall"],
                "dense512_top100_recall": sum512["dense_top100_recall"],
                "union_clean512_recall": sum512["union_pool_recall"],
                "pool256_size_mean": sum256["pool_size_mean"],
                "pool512_size_mean": sum512["pool_size_mean"],
            })

        domain_corpus_map[dom] = {d: t for d, t in zip(doc_ids, doc_texts) if d in needed_docs}
        del doc_ids, doc_texts
        gc.collect()

    # Macro recall rows
    for split in ["train", "dev"]:
        sub = [r for r in recall_records if r["split"] == split]
        recall_records.append({
            "split": split,
            "domain": "Macro",
            "num_queries": sum(r["num_queries"] for r in sub),
            "total_gold_docs": sum(r["total_gold_docs"] for r in sub),
            "bm25_clean_top50_recall": round(float(np.mean([r["bm25_clean_top50_recall"] for r in sub])), 4),
            "dense256_top100_recall": round(float(np.mean([r["dense256_top100_recall"] for r in sub])), 4),
            "union_clean256_recall": round(float(np.mean([r["union_clean256_recall"] for r in sub])), 4),
            "dense512_top100_recall": round(float(np.mean([r["dense512_top100_recall"] for r in sub])), 4),
            "union_clean512_recall": round(float(np.mean([r["union_clean512_recall"] for r in sub])), 4),
            "pool256_size_mean": round(float(np.mean([r["pool256_size_mean"] for r in sub])), 1),
            "pool512_size_mean": round(float(np.mean([r["pool512_size_mean"] for r in sub])), 1),
        })

    df_recall = pd.DataFrame(recall_records)
    df_recall.to_csv(table_dir / "candidate_recall_bm25_clean.csv", index=False)

    # Save candidate pool parquets
    df_p256_tr = pd.DataFrame(pool_256_rows["train"])
    df_p256_dv = pd.DataFrame(pool_256_rows["dev"])
    df_p512_tr = pd.DataFrame(pool_512_rows["train"])
    df_p512_dv = pd.DataFrame(pool_512_rows["dev"])
    df_p256_tr.to_parquet(proc_a3 / "candidates_clean256_train.parquet", index=False)
    df_p256_dv.to_parquet(proc_a3 / "candidates_clean256_dev.parquet", index=False)
    df_p512_tr.to_parquet(proc_a3 / "candidates_clean512_train.parquet", index=False)
    df_p512_dv.to_parquet(proc_a3 / "candidates_clean512_dev.parquet", index=False)

    # 5. Extract 13+ features on BM25-Clean@50 subset and re-run Classical LightGBM (5 seeds)
    c_train_cand = df_p256_tr[df_p256_tr["bm25_rank"] <= 50].copy()
    c_dev_cand = df_p256_dv[df_p256_dv["bm25_rank"] <= 50].copy()

    print("\nExtracting classical features on BM25-Clean@50 pool...")
    c_train_feat = extract_features_for_candidates(c_train_cand, domain_corpus_map, domain_tfidf_map, domain_queries_map)
    c_dev_feat = extract_features_for_candidates(c_dev_cand, domain_corpus_map, domain_tfidf_map, domain_queries_map)

    all_valid_docs = set().union(*valid_doc_ids_by_domain.values())
    expected_dev_qids = set(c_dev_feat["query_id"].unique())

    classical_seed_aggs = []
    classical_seed_r100 = []
    for seed in SEEDS:
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=c_cfg.get("n_estimators", 100),
            num_leaves=c_cfg.get("num_leaves", 15),
            learning_rate=c_cfg.get("learning_rate", 0.05),
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        X_tr = c_train_feat[c_features].values.astype(np.float32)
        y_tr = c_train_feat["label"].values.astype(np.int32)
        clf.fit(X_tr, y_tr)
        clf.booster_.save_model(str(ckpt_dir / f"classical_bm25clean_seed{seed}.txt"))

        dev_preds = clf.predict_proba(c_dev_feat[c_features].values.astype(np.float32))[:, 1]
        c_run = evaluate_predictions_to_run(c_dev_feat, dev_preds, top_k=100)
        run_file = run_dir / f"classical_bm25clean_seed{seed}.run"
        write_trec_run(run_file, c_run, run_id=f"classical_bm25clean_seed{seed}", top_k=100)
        val_res = validate_run_file(run_file, expected_qids=expected_dev_qids, valid_doc_ids=all_valid_docs)
        assert val_res["is_valid"], f"Classical BM25-Clean run invalid: {val_res['errors']}"

        _, c_agg = evaluate_system_on_dev(c_run, dev_qrels_by_domain)
        classical_seed_aggs.append(c_agg)
        classical_seed_r100.append(float(np.mean([recall_at_100_for_run(c_run, dev_qrels_by_domain[d]) for d in DOMAINS])))

    # 6. Build before-vs-after comparison table
    a2_main = pd.read_csv(ROOT / "outputs" / "a2" / "tables" / "main_results.csv").set_index("System")
    a2_recall = pd.read_csv(ROOT / "outputs" / "a2" / "tables" / "candidate_recall.csv")
    a2_dev_macro_rec = a2_recall[(a2_recall["split"] == "dev") & (a2_recall["domain"] == "Macro")].iloc[0]

    def agg_row(name: str, per_dom_scores: dict, r100_map: dict, note: str) -> dict:
        agg = aggregate_scores(per_dom_scores)
        return {
            "System": name,
            "quant_ndcg10": f"{agg['per_domain']['quant']['ndcg_cut_10']:.4f}",
            "law_ndcg10": f"{agg['per_domain']['law']['ndcg_cut_10']:.4f}",
            "workplace_ndcg10": f"{agg['per_domain']['workplace']['ndcg_cut_10']:.4f}",
            "macro_ndcg10": f"{agg['macro']['ndcg_cut_10']:.4f}",
            "Recall@10": f"{agg['macro']['recall_10']:.4f}",
            "Recall@100": f"{float(np.mean(list(r100_map.values()))):.4f}",
            "MAP@10": f"{agg['macro']['map_cut_10']:.4f}",
            "MRR": f"{agg['macro']['recip_rank']:.4f}",
            "Note": note,
        }

    def fmt_mean_std(vals: List[float]) -> str:
        return f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"

    agg_bm25_raw = aggregate_scores({d: evaluate_run_per_query(read_trec_run(ROOT / "outputs" / "a2" / "runs" / f"bm25_{d}_dev.run"), dev_qrels_by_domain[d]) for d in DOMAINS})
    bm25_raw_r100 = {d: recall_at_100_for_run(read_trec_run(ROOT / "outputs" / "a2" / "runs" / f"bm25_{d}_dev.run"), dev_qrels_by_domain[d]) for d in DOMAINS}
    agg_rrf_a2 = aggregate_scores({d: evaluate_run_per_query(read_trec_run(ROOT / "outputs" / "a2" / "runs" / f"rrf_{d}_dev.run"), dev_qrels_by_domain[d]) for d in DOMAINS})
    rrf_a2_r100 = {d: recall_at_100_for_run(read_trec_run(ROOT / "outputs" / "a2" / "runs" / f"rrf_{d}_dev.run"), dev_qrels_by_domain[d]) for d in DOMAINS}

    rerun_rows = [
        {
            "System": "BM25 (StarterKit raw, A2)",
            "quant_ndcg10": f"{agg_bm25_raw['per_domain']['quant']['ndcg_cut_10']:.4f}",
            "law_ndcg10": f"{agg_bm25_raw['per_domain']['law']['ndcg_cut_10']:.4f}",
            "workplace_ndcg10": f"{agg_bm25_raw['per_domain']['workplace']['ndcg_cut_10']:.4f}",
            "macro_ndcg10": f"{agg_bm25_raw['macro']['ndcg_cut_10']:.4f}",
            "Recall@10": f"{agg_bm25_raw['macro']['recall_10']:.4f}",
            "Recall@100": f"{float(np.mean(list(bm25_raw_r100.values()))):.4f}",
            "MAP@10": f"{agg_bm25_raw['macro']['map_cut_10']:.4f}",
            "MRR": f"{agg_bm25_raw['macro']['recip_rank']:.4f}",
            "Note": f"A2 baseline; BM25@50 pool recall={a2_dev_macro_rec['bm25_top50_recall']:.4f}",
        },
        agg_row("BM25-Clean (noHTML+SW, k1=1.2, b=0.75)", bm25_clean_dev_scores, bm25_clean_r100, "Fixed HTML/stopwords/length-norm"),
        {
            "System": "Classical LGBM (A2: BM25-Raw@50)",
            "quant_ndcg10": f"{float(a2_main.loc['Classical LightGBM (pointwise, BM25 top-50)', 'quant_ndcg10']):.4f}",
            "law_ndcg10": f"{float(a2_main.loc['Classical LightGBM (pointwise, BM25 top-50)', 'law_ndcg10']):.4f}",
            "workplace_ndcg10": f"{float(a2_main.loc['Classical LightGBM (pointwise, BM25 top-50)', 'workplace_ndcg10']):.4f}",
            "macro_ndcg10": f"{float(a2_main.loc['Classical LightGBM (pointwise, BM25 top-50)', 'macro_ndcg10']):.4f}",
            "Recall@10": f"{float(a2_main.loc['Classical LightGBM (pointwise, BM25 top-50)', 'Recall@10']):.4f}",
            "Recall@100": "N/A",
            "MAP@10": f"{float(a2_main.loc['Classical LightGBM (pointwise, BM25 top-50)', 'MAP@10']):.4f}",
            "MRR": f"{float(a2_main.loc['Classical LightGBM (pointwise, BM25 top-50)', 'MRR']):.4f}",
            "Note": "A2 BM25@50 pool (recall=0.1172)",
        },
        {
            "System": "Classical LGBM (BM25-Clean@50, 5 seeds)",
            "quant_ndcg10": fmt_mean_std([a["per_domain"]["quant"]["ndcg_cut_10"] for a in classical_seed_aggs]),
            "law_ndcg10": fmt_mean_std([a["per_domain"]["law"]["ndcg_cut_10"] for a in classical_seed_aggs]),
            "workplace_ndcg10": fmt_mean_std([a["per_domain"]["workplace"]["ndcg_cut_10"] for a in classical_seed_aggs]),
            "macro_ndcg10": fmt_mean_std([a["macro"]["ndcg_cut_10"] for a in classical_seed_aggs]),
            "Recall@10": fmt_mean_std([a["macro"]["recall_10"] for a in classical_seed_aggs]),
            "Recall@100": fmt_mean_std(classical_seed_r100),
            "MAP@10": fmt_mean_std([a["macro"]["map_cut_10"] for a in classical_seed_aggs]),
            "MRR": fmt_mean_std([a["macro"]["recip_rank"] for a in classical_seed_aggs]),
            "Note": "Re-run on BM25-Clean@50 pool",
        },
        {
            "System": "RRF (BM25-Raw + Dense-256, A2)",
            "quant_ndcg10": f"{agg_rrf_a2['per_domain']['quant']['ndcg_cut_10']:.4f}",
            "law_ndcg10": f"{agg_rrf_a2['per_domain']['law']['ndcg_cut_10']:.4f}",
            "workplace_ndcg10": f"{agg_rrf_a2['per_domain']['workplace']['ndcg_cut_10']:.4f}",
            "macro_ndcg10": f"{agg_rrf_a2['macro']['ndcg_cut_10']:.4f}",
            "Recall@10": f"{agg_rrf_a2['macro']['recall_10']:.4f}",
            "Recall@100": f"{float(np.mean(list(rrf_a2_r100.values()))):.4f}",
            "MAP@10": f"{agg_rrf_a2['macro']['map_cut_10']:.4f}",
            "MRR": f"{agg_rrf_a2['macro']['recip_rank']:.4f}",
            "Note": "A2 RRF",
        },
        agg_row("RRF-Clean (BM25-Clean + Dense-256)", rrf_clean_dev_scores, rrf_clean_r100, "RRF with BM25-Clean"),
        agg_row("RRF-Clean512 (BM25-Clean + Dense-512)", rrf_clean512_dev_scores, rrf_clean512_r100, "RRF with BM25-Clean + Dense-512"),
        agg_row("Frozen Dense-256 (bge-small)", dense256_dev_scores, dense256_r100, "Reference"),
        agg_row("Frozen Dense-512 (bge-small)", dense512_dev_scores, dense512_r100, "Reference (A6a)"),
    ]

    df_reruns = pd.DataFrame(rerun_rows)
    df_reruns.to_csv(table_dir / "bm25_sanity_reruns.csv", index=False)

    # Append Section 5 to outputs/a3/bm25_sanity.md
    sanity_md = out_a3 / "bm25_sanity.md"
    existing_md = sanity_md.read_text(encoding="utf-8") if sanity_md.exists() else ""
    marker = "\n## 5. Impact of BM25-Clean Fix"
    if marker in existing_md:
        existing_md = existing_md[: existing_md.index(marker)]

    dev_rec_macro = df_recall[(df_recall["split"] == "dev") & (df_recall["domain"] == "Macro")].iloc[0]
    add_lines = [
        "",
        "## 5. Impact of BM25-Clean Fix on Affected Baselines, Candidate Pools, and Classical LightGBM",
        "",
        "### Candidate Pool Gold Recall (Dev Macro)",
        f"- **A2 Raw BM25@50 Recall**: `{a2_dev_macro_rec['bm25_top50_recall']:.4f}` → **A3 BM25-Clean@50 Recall**: **`{dev_rec_macro['bm25_clean_top50_recall']:.4f}`**",
        f"- **A2 Union (Raw BM25 + Dense-256) Recall**: `{a2_dev_macro_rec['union_pool_recall']:.4f}` → **A3 Clean-Union-256 Recall**: **`{dev_rec_macro['union_clean256_recall']:.4f}`**",
        f"- **A3 Clean-Union-512 (BM25-Clean@100 + Dense-512@100) Recall**: **`{dev_rec_macro['union_clean512_recall']:.4f}`** (vs Dense-512@100 alone: `{dev_rec_macro['dense512_top100_recall']:.4f}`)",
        "",
        "### Re-run Comparison Table (`outputs/a3/tables/bm25_sanity_reruns.csv`)",
        "",
        "| System | quant | law | workplace | Macro nDCG@10 | Recall@10 | Recall@100 | MAP@10 | MRR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rerun_rows:
        add_lines.append(
            f"| {r['System']} | {r['quant_ndcg10']} | {r['law_ndcg10']} | {r['workplace_ndcg10']} | "
            f"**{r['macro_ndcg10']}** | {r['Recall@10']} | {r['Recall@100']} | {r['MAP@10']} | {r['MRR']} |"
        )
    sanity_md.write_text(existing_md + "\n".join(add_lines) + "\n", encoding="utf-8")

    # Write deviations.md
    dev_md = out_a3 / "deviations.md"
    dev_md.write_text(
        "# Protocol Deviations from Assignment 2\n\n"
        "## D1: BM25 Preprocessing & Length-Normalization Fix + `eval_utils.py` Zero-Score Bug Fix\n\n"
        "- **Finding**: `starter_kit/starter_kit/bm25.py` ($k_1=0.9, b=0.4$, alphanumeric regex, no HTML stripping, no stopword removal) reproduces `0.01588` Macro nDCG@10 on `quant/law/workplace` dev bit-for-bit. Official upstream Lucene BM25 (`BASELINE_RESULTS.md`) achieves `0.1147` across all 13 domains, but only `0.0347` on `quant/law/workplace` (`quant=0.0237, law=0.0574, workplace=0.0230`). On StackExchange posts (median 145–151 tokens, max >30k), retaining `<p>` tags and English stopwords with weak length normalization ($b=0.4$) severely biases BM25 toward multi-thousand-token outlier documents.\n"
        "- **Action / Deviation**:\n"
        "  1. Fixed latent rank-inversion bug in `src/a2/eval_utils.py` (`evaluate_run_per_query`) where `score == 0.0` was unconditionally rewritten to `float(10000 - rank)` even when positive scores existed.\n"
        "  2. Added `BM25-Clean` (HTML tag removal `<[^>]+>`, English stopword removal, $k_1=1.2, b=0.75$, BM25+ IDF) alongside the raw StarterKit BM25 (`0.0159`) for full continuity.\n"
        "  3. Re-ran affected downstream baselines (`RRF-Clean`, `RRF-Clean512`), A3 union candidate pools (`data/processed/a3/candidates_clean{256,512}_{train,dev}.parquet`), and Classical LightGBM on `BM25-Clean@50` (`outputs/a3/tables/bm25_sanity_reruns.csv`), leaving `outputs/a2/` untouched.\n",
        encoding="utf-8",
    )

    log_saved_baseline_runs()
    print("\n" + "=" * 80)
    print(df_reruns.to_string(index=False))
    print(f"\nCompleted BM25-Clean re-runs in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
