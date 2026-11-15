"""
src/a2/trivial_baselines.py
Evaluates trivial retrieval baselines on dev split:
1. Random ranking across 5 random seeds (mean and std).
2. Query-independent length heuristic priors (shortest-first and longest-first).
"""
import sys
import os
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import yaml

# Trivial baselines establish empirical performance floors under extreme sparsity.
# Because positive target density is <0.01% (1-5 gold docs out of 25k-43k passages),
# random ranking expected nDCG@10 is near 0.0, while length priors test whether document
# verbosity acts as an ungrounded shortcut feature that artificially inflates retrieval scores.

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_queries_1a, load_qrels
from src.a2.eval_utils import (
    evaluate_run_per_query,
    aggregate_scores,
    write_trec_run,
    validate_run_file,
    METRICS,
)


def load_yaml_config(config_path: Path | str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_trivial_baselines(config_path: str = "configs/base.yaml") -> pd.DataFrame:
    cfg = load_yaml_config(ROOT / config_path)
    domains = cfg.get("domains", ["quant", "law", "workplace"])
    seeds = cfg.get("seeds", [42, 43, 44, 45, 46])
    data_root = ROOT / cfg.get("paths", {}).get("data_root", "data/raw/track1_tempo")
    run_dir = ROOT / cfg.get("paths", {}).get("run_dir", "outputs/a2/runs")
    table_dir = ROOT / cfg.get("paths", {}).get("table_dir", "outputs/a2/tables")

    run_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("RUNNING TRIVIAL BASELINES (Random & Length Heuristics)")
    print(f"Domains: {domains} | Seeds: {seeds}")
    print("=" * 70)

    # Load dev data for each domain
    domain_data = {}
    for domain in domains:
        d_dir = data_root / domain
        doc_ids, doc_texts = load_corpus(d_dir)
        dev_queries = load_queries_1a(d_dir, "dev")
        dev_qrels = load_qrels(d_dir, "dev")
        domain_data[domain] = {
            "doc_ids": doc_ids,
            "doc_texts": doc_texts,
            "queries": dev_queries,
            "qrels": dev_qrels,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # 1. Random Ranking Baseline (5 seeds)
    # ──────────────────────────────────────────────────────────────────────────
    print("\n--- 1. Evaluating Random Ranking Baseline across 5 seeds ---")
    random_seed_results = []  # list of aggregated dicts per seed

    for seed in seeds:
        seed_domain_per_query = {}
        for domain in domains:
            d_info = domain_data[domain]
            doc_ids = np.array(d_info["doc_ids"])
            q_list = d_info["queries"]
            qrels = d_info["qrels"]
            n_docs = len(doc_ids)

            rng = np.random.RandomState(seed)
            run_dict = {}
            for q in q_list:
                qid = q["id"]
                # Shuffle corpus and take top 100
                perm = rng.permutation(n_docs)[:100]
                shuffled_docs = doc_ids[perm]
                run_dict[qid] = [(d, float(100 - r)) for r, d in enumerate(shuffled_docs, start=1)]

            # Write run file
            run_file = run_dir / f"random_{domain}_dev_s{seed}.run"
            write_trec_run(run_file, run_dict, run_id=f"random_s{seed}", top_k=100)

            # Validate
            val = validate_run_file(run_file, expected_qids=set(qrels.keys()), valid_doc_ids=set(doc_ids))
            assert val["is_valid"], f"Validation failed for {run_file}: {val['errors']}"

            # Evaluate
            per_q = evaluate_run_per_query(run_dict, qrels)
            seed_domain_per_query[domain] = per_q

        seed_agg = aggregate_scores(seed_domain_per_query)
        random_seed_results.append(seed_agg)
        print(f"  Seed {seed} -> Macro nDCG@10: {seed_agg['macro']['ndcg_cut_10']:.6f}")

    # Compute mean and std across seeds for Random
    random_summary = {}
    for domain in domains:
        random_summary[domain] = {}
        for m in METRICS:
            scores = [r["per_domain"][domain][m] for r in random_seed_results]
            random_summary[domain][f"{m}_mean"] = float(np.mean(scores))
            random_summary[domain][f"{m}_std"] = float(np.std(scores))

    random_macro_summary = {}
    for m in METRICS:
        scores = [r["macro"][m] for r in random_seed_results]
        random_macro_summary[f"{m}_mean"] = float(np.mean(scores))
        random_macro_summary[f"{m}_std"] = float(np.std(scores))

    # ──────────────────────────────────────────────────────────────────────────
    # 2. Length-based Heuristic Priors (Shortest-first and Longest-first)
    # ──────────────────────────────────────────────────────────────────────────
    print("\n--- 2. Evaluating Length Heuristic Priors (Shortest / Longest) ---")
    length_variants = ["shortest", "longest"]
    length_results = {}

    for variant in length_variants:
        variant_domain_per_query = {}
        for domain in domains:
            d_info = domain_data[domain]
            doc_ids = d_info["doc_ids"]
            doc_texts = d_info["doc_texts"]
            q_list = d_info["queries"]
            qrels = d_info["qrels"]

            # Compute doc lengths
            doc_lengths = [(d, len(t.split())) for d, t in zip(doc_ids, doc_texts)]
            # Sort: shortest-first ascending, longest-first descending
            if variant == "shortest":
                sorted_docs = sorted(doc_lengths, key=lambda x: (x[1], x[0]))[:100]
            else:
                sorted_docs = sorted(doc_lengths, key=lambda x: (-x[1], x[0]))[:100]

            run_dict = {}
            for q in q_list:
                qid = q["id"]
                run_dict[qid] = [(d, float(100 - r)) for r, (d, _) in enumerate(sorted_docs, start=1)]

            # Write run file
            run_file = run_dir / f"heuristic_{variant}_{domain}_dev.run"
            write_trec_run(run_file, run_dict, run_id=f"heuristic_{variant}", top_k=100)

            # Validate
            val = validate_run_file(run_file, expected_qids=set(qrels.keys()), valid_doc_ids=set(doc_ids))
            assert val["is_valid"], f"Validation failed for {run_file}: {val['errors']}"

            # Evaluate
            per_q = evaluate_run_per_query(run_dict, qrels)
            variant_domain_per_query[domain] = per_q

        agg = aggregate_scores(variant_domain_per_query)
        length_results[variant] = agg
        print(f"  Heuristic {variant.capitalize()} -> Macro nDCG@10: {agg['macro']['ndcg_cut_10']:.6f}")

    # ──────────────────────────────────────────────────────────────────────────
    # 3. Compile Consolidated Trivial Baselines Table
    # ──────────────────────────────────────────────────────────────────────────
    rows = []

    # Random Row (with mean ± std)
    row_rand = {
        "Baseline": "Random Ranking (5-seed mean ± std)",
        "Metric": "ndcg_cut_10",
    }
    for d in domains:
        mean_v = random_summary[d]["ndcg_cut_10_mean"]
        std_v = random_summary[d]["ndcg_cut_10_std"]
        row_rand[f"{d}"] = f"{mean_v:.5f} ± {std_v:.5f}"
    macro_mean_v = random_macro_summary["ndcg_cut_10_mean"]
    macro_std_v = random_macro_summary["ndcg_cut_10_std"]
    row_rand["Macro"] = f"{macro_mean_v:.5f} ± {macro_std_v:.5f}"
    rows.append(row_rand)

    # Heuristic Shortest Row
    row_short = {
        "Baseline": "Heuristic (Shortest First)",
        "Metric": "ndcg_cut_10",
    }
    for d in domains:
        row_short[d] = f"{length_results['shortest']['per_domain'][d]['ndcg_cut_10']:.5f}"
    row_short["Macro"] = f"{length_results['shortest']['macro']['ndcg_cut_10']:.5f}"
    rows.append(row_short)

    # Heuristic Longest Row
    row_long = {
        "Baseline": "Heuristic (Longest First)",
        "Metric": "ndcg_cut_10",
    }
    for d in domains:
        row_long[d] = f"{length_results['longest']['per_domain'][d]['ndcg_cut_10']:.5f}"
    row_long["Macro"] = f"{length_results['longest']['macro']['ndcg_cut_10']:.5f}"
    rows.append(row_long)

    # Also add rows for other metrics (MAP@10, Recall@10, MRR)
    for m in ["map_cut_10", "recall_10", "recip_rank"]:
        # Random
        r_row = {"Baseline": "Random Ranking", "Metric": m}
        for d in domains:
            r_row[d] = f"{random_summary[d][f'{m}_mean']:.5f} ± {random_summary[d][f'{m}_std']:.5f}"
        r_row["Macro"] = f"{random_macro_summary[f'{m}_mean']:.5f} ± {random_macro_summary[f'{m}_std']:.5f}"
        rows.append(r_row)

        # Shortest
        s_row = {"Baseline": "Heuristic (Shortest First)", "Metric": m}
        for d in domains:
            s_row[d] = f"{length_results['shortest']['per_domain'][d][m]:.5f}"
        s_row["Macro"] = f"{length_results['shortest']['macro'][m]:.5f}"
        rows.append(s_row)

        # Longest
        l_row = {"Baseline": "Heuristic (Longest First)", "Metric": m}
        for d in domains:
            l_row[d] = f"{length_results['longest']['per_domain'][d][m]:.5f}"
        l_row["Macro"] = f"{length_results['longest']['macro'][m]:.5f}"
        rows.append(l_row)

    df_out = pd.DataFrame(rows)
    table_path = table_dir / "trivial_baselines.csv"
    df_out.to_csv(table_path, index=False)
    print(f"\nSaved trivial baselines to {table_path}")
    print("\n" + df_out.to_string(index=False))

    return df_out


if __name__ == "__main__":
    cfg_arg = sys.argv[1] if len(sys.argv) > 1 else "configs/base.yaml"
    run_trivial_baselines(cfg_arg)
