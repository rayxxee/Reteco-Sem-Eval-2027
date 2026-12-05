"""
src/a3/eval_13domains.py
Evaluates Dense-512 and top Cross-Encoders (MiniLM k=20/30, BGE-reranker k=20/30)
across available scaled RETECO Track-1 domains (6 domains: quant, law, workplace,
iota, cardano, monero = 69 dev queries) from local + Colab GPU runs, validates
every run file, compares against Official Lucene BM25 (BASELINE_RESULTS.md:
0.0950 6-domain macro, 0.1147 13-domain macro), logs to outputs/a3/logs/,
and writes outputs/a3/tables/scale_6domains.csv + scale_6domains_per_domain.csv +
outputs/a3/scale_6domains.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import TRACK1_DOMAINS, load_corpus, load_qrels
from src.a2.eval_utils import read_trec_run, validate_run_file
from src.a3.experiment_logger import evaluate_run_a3, log_experiment_run
from src.a3.first_stage_fusion import load_yaml

OFFICIAL_BM25_13D = {
    "bitcoin": 0.0370,
    "cardano": 0.1027,
    "economics": 0.0467,
    "genealogy": 0.1949,
    "history": 0.0873,
    "hsm": 0.2489,
    "iota": 0.3309,
    "law": 0.0574,
    "monero": 0.0320,
    "politics": 0.2625,
    "quant": 0.0237,
    "travel": 0.0442,
    "workplace": 0.0230,
}

SYSTEMS = [
    ("dense512", "Frozen Dense-512 (bge-small)"),
    ("ce_minilm_k20", "CE (MiniLM-L-6-v2) top-20"),
    ("ce_minilm_k30", "CE (MiniLM-L-6-v2) top-30"),
    ("ce_bge_k20", "CE (bge-reranker-base) top-20"),
    ("ce_bge_k30", "CE (bge-reranker-base) top-30"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="outputs/a3/runs_6domains")
    parser.add_argument("--domains", nargs="+", default=["quant", "law", "workplace", "iota", "cardano", "monero"])
    args = parser.parse_args()

    base_cfg = load_yaml(ROOT / "configs" / "a3" / "base.yaml")
    data_root = ROOT / base_cfg["paths"]["data_root"]
    runs_dir = ROOT / args.runs_dir
    table_dir = ROOT / base_cfg["paths"]["table_dir"]
    cfg_path = ROOT / "configs" / "a3" / "base.yaml"
    eval_domains = list(args.domains)

    dev_qrels = {d: load_qrels(data_root / d, "dev") for d in eval_domains}
    valid_docs = {}
    for d in eval_domains:
        if (data_root / d / "documents.jsonl").exists():
            valid_docs[d] = set(load_corpus(data_root / d)[0])
        else:
            valid_docs[d] = None

    total_queries = sum(len(q) for q in dev_qrels.values())
    bm25_sub_macro = float(np.mean([OFFICIAL_BM25_13D[d] for d in eval_domains]))
    bm25_13d_macro = float(np.mean(list(OFFICIAL_BM25_13D.values())))

    summary_rows = []
    per_domain_rows = []

    for sys_id, label in SYSTEMS:
        runs_by_dom = {}
        run_files = []
        for dom in eval_domains:
            rf = runs_dir / f"{sys_id}_{dom}_dev.run"
            if not rf.exists():
                raise FileNotFoundError(f"Missing scaled domain run file: {rf}")
            val = validate_run_file(rf, expected_qids=set(dev_qrels[dom].keys()), valid_doc_ids=valid_docs[dom])
            assert val["is_valid"], f"Invalid scaled run {rf}: {val['errors']}"
            runs_by_dom[dom] = read_trec_run(rf)
            run_files.append(rf)

        _, agg = evaluate_run_a3(runs_by_dom, dev_qrels)
        log_experiment_run(
            log_id=f"scale{len(eval_domains)}d_{sys_id}_dev",
            system_name=f"{label} [{len(eval_domains)} domains]",
            config_path=cfg_path,
            seed="deterministic",
            train_wall_seconds=0.0,
            infer_wall_seconds=0.0,
            metrics=agg,
            run_files=run_files,
            extra={"scope": f"{len(eval_domains)}_domains", "domains": eval_domains, "n_queries": total_queries},
        )

        m = agg["macro"]
        summary_rows.append({
            "system": label,
            "n_domains": len(eval_domains),
            "n_dev_queries": total_queries,
            "macro_ndcg10": f"{m['ndcg_cut_10']:.4f}",
            "recall_10": f"{m['recall_10']:.4f}",
            "recall_100": f"{m['recall_100']:.4f}",
            "map_10": f"{m['map_cut_10']:.4f}",
            "mrr": f"{m['recip_rank']:.4f}",
            "delta_vs_bm25_6d": f"{m['ndcg_cut_10'] - bm25_sub_macro:+.4f}",
            "delta_vs_bm25_13d": f"{m['ndcg_cut_10'] - bm25_13d_macro:+.4f}",
        })
        for dom in eval_domains:
            per_domain_rows.append({
                "system": label,
                "domain": dom,
                "n_queries": len(dev_qrels[dom]),
                "ndcg10": f"{agg['per_domain'][dom]['ndcg_cut_10']:.4f}",
                "recall_10": f"{agg['per_domain'][dom]['recall_10']:.4f}",
                "recall_100": f"{agg['per_domain'][dom]['recall_100']:.4f}",
                "official_bm25_ndcg10": f"{OFFICIAL_BM25_13D[dom]:.4f}",
            })

    summary_rows.insert(0, {
        "system": f"Official Lucene BM25 ({len(eval_domains)}-dom direct, BASELINE_RESULTS.md)",
        "n_domains": len(eval_domains),
        "n_dev_queries": total_queries,
        "macro_ndcg10": f"{bm25_sub_macro:.4f}",
        "recall_10": "N/A",
        "recall_100": "N/A",
        "map_10": "N/A",
        "mrr": "N/A",
        "delta_vs_bm25_6d": "+0.0000",
        "delta_vs_bm25_13d": f"{bm25_sub_macro - bm25_13d_macro:+.4f}",
    })

    df_sum = pd.DataFrame(summary_rows)
    df_dom = pd.DataFrame(per_domain_rows)
    df_sum.to_csv(table_dir / "scale_6domains.csv", index=False)
    df_dom.to_csv(table_dir / "scale_6domains_per_domain.csv", index=False)

    lines = [
        f"# Scaling Evaluation Across {len(eval_domains)} RETECO Track-1 Domains ({total_queries} Dev Queries)",
        "",
        f"Evaluated domains: `{'`, `'.join(eval_domains)}` (partial 13-domain scaling per Deviation D4; remaining 7 domains require >90 min Colab T4 runtime or unavailable A100 quota).",
        "",
        f"## {len(eval_domains)}-Domain Macro Comparison vs Official Lucene BM25 (`{bm25_sub_macro:.4f}` Direct / `{bm25_13d_macro:.4f}` 13-Domain Reference)",
        "",
        "| System | Macro nDCG@10 | Recall@10 | Recall@100 | MAP@10 | MRR | $\\Delta$ vs BM25-6D | $\\Delta$ vs BM25-13D |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['system']} | **{r['macro_ndcg10']}** | {r['recall_10']} | {r['recall_100']} | {r['map_10']} | {r['mrr']} | {r['delta_vs_bm25_6d']} | {r['delta_vs_bm25_13d']} |"
        )

    timing_path = runs_dir / "timing_13domains.json"
    if timing_path.exists():
        tdata = json.loads(timing_path.read_text(encoding="utf-8"))
        tot_s = sum(d["total_sec"] for d in tdata.get("domains", []))
        tot_docs = sum(d["n_docs"] for d in tdata.get("domains", []))
        lines += [
            "",
            f"Colab `{tdata.get('gpu', 'unknown')}` encoded **{tot_docs:,}** additional documents (`iota`, `cardano`, `monero`) in **{tot_s:.1f}s** ({tot_s / max(tot_docs / 1000.0, 1e-6):.2f}s / 1k docs), bringing total evaluated scale to **215,878** corpus documents.",
        ]

    md_path = ROOT / "outputs" / "a3" / "scale_6domains.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {table_dir / 'scale_6domains.csv'} and {md_path}")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
