"""
src/a2/candidates.py
Candidate generator: builds the union candidate pool (BM25 top-100 + Dense top-100)
for train and dev splits across quant, law, and workplace domains.
Saves data/processed/a2/candidates_<split>.parquet and outputs/a2/tables/candidate_recall.csv.
"""
import sys
import os
from pathlib import Path
from typing import Dict, List, Tuple, Set, Any
from collections import defaultdict

import yaml
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_queries_1a, load_qrels
from src.evaluate import read_trec_run


def load_yaml(config_path: Path | str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_trec_run_with_scores(path: Path | str) -> Dict[str, List[Tuple[str, float, int]]]:
    """
    Read TREC run returning {qid: [(doc_id, score, rank), ...]} up to top 100.
    """
    run_raw = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6:
                qid, _, docid, rank, score, _ = parts
                run_raw[qid].append((docid, float(score), int(rank)))
                
    # Sort by rank ascending and take top 100
    out = {}
    for qid, items in run_raw.items():
        # Deduplicate
        seen = set()
        deduped = []
        for docid, score, rank in sorted(items, key=lambda x: x[2]):
            if docid not in seen:
                seen.add(docid)
                deduped.append((docid, score, len(deduped) + 1))
            if len(deduped) >= 100:
                break
        out[qid] = deduped
    return out


def generate_candidate_pools(config_path: str = "configs/base.yaml") -> Dict[str, Any]:
    cfg = load_yaml(ROOT / config_path)
    domains = cfg.get("domains", ["quant", "law", "workplace"])
    paths = cfg.get("paths", {})
    data_root = ROOT / paths.get("data_root", "data/raw/track1_tempo")
    
    proc_dir = ROOT / "data" / "processed" / "a2"
    table_dir = ROOT / "outputs" / "a2" / "tables"
    proc_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("BUILDING CANDIDATE POOLS (Union of BM25@100 and Dense@100)")
    print(f"Domains: {domains} | Splits: ['train', 'dev']")
    print("=" * 80)

    recall_records = []

    for split in ["train", "dev"]:
        print(f"\nProcessing Split: {split.upper()}...")
        split_rows = []
        macro_b50_list = []
        macro_d100_list = []
        macro_union_list = []

        for domain in domains:
            d_dir = data_root / domain
            qrels = load_qrels(d_dir, split)
            expected_qids = sorted(list(qrels.keys()))

            # Load BM25 and Dense run files
            bm25_file = ROOT / "outputs" / "runs" / f"bm25_official_{domain}_{split}.trec"
            dense_file = ROOT / "outputs" / "runs" / f"dense_{domain}_{split}.trec"

            if not bm25_file.exists() or not dense_file.exists():
                raise FileNotFoundError(f"Missing run files for {domain} {split}: {bm25_file} or {dense_file}")

            bm25_runs = read_trec_run_with_scores(bm25_file)
            dense_runs = read_trec_run_with_scores(dense_file)

            total_gold_docs = sum(len(docs) for docs in qrels.values())
            query_pool_sizes = []
            
            q_b50_recalls = []
            q_d100_recalls = []
            q_union_recalls = []

            for qid in expected_qids:
                b_items = bm25_runs.get(qid, [])
                d_items = dense_runs.get(qid, [])

                b_map = {doc: (score, rank) for doc, score, rank in b_items}
                d_map = {doc: (score, rank) for doc, score, rank in d_items}

                # Min observed scores as fill values for missing items
                min_b_score = min([s for _, s, _ in b_items]) if b_items else 0.0
                min_d_score = min([s for _, s, _ in d_items]) if d_items else 0.0

                # Form union of document IDs
                union_doc_ids = set(b_map.keys()) | set(d_map.keys())
                query_pool_sizes.append(len(union_doc_ids))

                gold_set = qrels.get(qid, set())
                n_gold = len(gold_set)

                # Track hits
                b50_docs = {doc for doc, _, rank in b_items if rank <= 50}
                d100_docs = set(d_map.keys())

                b50_hits = len(b50_docs & gold_set)
                d100_hits = len(d100_docs & gold_set)
                union_hits = len(union_doc_ids & gold_set)

                q_b50_recalls.append(b50_hits / n_gold if n_gold > 0 else 0.0)
                q_d100_recalls.append(d100_hits / n_gold if n_gold > 0 else 0.0)
                q_union_recalls.append(union_hits / n_gold if n_gold > 0 else 0.0)

                for doc_id in sorted(union_doc_ids):
                    in_bm25 = 1 if doc_id in b_map else 0
                    in_dense = 1 if doc_id in d_map else 0

                    if in_bm25:
                        b_score, b_rank = b_map[doc_id]
                    else:
                        b_score, b_rank = min_b_score, 101

                    if in_dense:
                        d_score, d_rank = d_map[doc_id]
                    else:
                        d_score, d_rank = min_d_score, 101

                    label = 1 if doc_id in gold_set else 0

                    split_rows.append({
                        "domain": domain,
                        "query_id": qid,
                        "doc_id": doc_id,
                        "bm25_score": float(b_score),
                        "bm25_rank": int(b_rank),
                        "dense_score": float(d_score),
                        "dense_rank": int(d_rank),
                        "in_bm25": int(in_bm25),
                        "in_dense": int(in_dense),
                        "label": int(label),
                    })

            # Domain summaries
            m_b50 = float(np.mean(q_b50_recalls)) if q_b50_recalls else 0.0
            m_d100 = float(np.mean(q_d100_recalls)) if q_d100_recalls else 0.0
            m_union = float(np.mean(q_union_recalls)) if q_union_recalls else 0.0

            macro_b50_list.append(m_b50)
            macro_d100_list.append(m_d100)
            macro_union_list.append(m_union)

            recall_records.append({
                "split": split,
                "domain": domain,
                "num_queries": len(expected_qids),
                "total_gold_docs": total_gold_docs,
                "pool_size_mean": round(float(np.mean(query_pool_sizes)), 1),
                "pool_size_min": int(np.min(query_pool_sizes)),
                "pool_size_max": int(np.max(query_pool_sizes)),
                "bm25_top50_recall": round(m_b50, 4),
                "dense_top100_recall": round(m_d100, 4),
                "union_pool_recall": round(m_union, 4),
                "gain_over_bm50": round(m_union - m_b50, 4),
                "gain_over_dense100": round(m_union - m_d100, 4),
            })

            print(f"  [{domain.capitalize()} {split}] Queries={len(expected_qids)} | Pool Size={np.mean(query_pool_sizes):.1f} | "
                  f"BM25@50 Recall={m_b50:.2%} | Dense@100 Recall={m_d100:.2%} | Union Recall={m_union:.2%} (Upper Bound)")

        # Add macro row for split
        recall_records.append({
            "split": split,
            "domain": "Macro",
            "num_queries": sum(r["num_queries"] for r in recall_records if r["split"] == split and r["domain"] != "Macro"),
            "total_gold_docs": sum(r["total_gold_docs"] for r in recall_records if r["split"] == split and r["domain"] != "Macro"),
            "pool_size_mean": round(float(np.mean([r["pool_size_mean"] for r in recall_records if r["split"] == split and r["domain"] != "Macro"])), 1),
            "pool_size_min": min(r["pool_size_min"] for r in recall_records if r["split"] == split and r["domain"] != "Macro"),
            "pool_size_max": max(r["pool_size_max"] for r in recall_records if r["split"] == split and r["domain"] != "Macro"),
            "bm25_top50_recall": round(float(np.mean(macro_b50_list)), 4),
            "dense_top100_recall": round(float(np.mean(macro_d100_list)), 4),
            "union_pool_recall": round(float(np.mean(macro_union_list)), 4),
            "gain_over_bm50": round(float(np.mean(macro_union_list) - np.mean(macro_b50_list)), 4),
            "gain_over_dense100": round(float(np.mean(macro_union_list) - np.mean(macro_d100_list)), 4),
        })

        # Save parquet for split
        df_split = pd.DataFrame(split_rows)
        out_parquet = proc_dir / f"candidates_{split}.parquet"
        df_split.to_parquet(out_parquet, index=False)
        print(f"  Saved {len(df_split):,} candidate rows to {out_parquet}")

    df_recall = pd.DataFrame(recall_records)
    out_csv = table_dir / "candidate_recall.csv"
    df_recall.to_csv(out_csv, index=False)
    print(f"\nSaved candidate recall upper bounds to {out_csv}")
    print("\n" + df_recall.to_string(index=False))

    return {
        "recall_summary": df_recall,
    }


if __name__ == "__main__":
    generate_candidate_pools()
