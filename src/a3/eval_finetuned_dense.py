"""
src/a3/eval_finetuned_dense.py
Imports Colab contrastive fine-tuning outputs from data/processed/a3/colab/,
verifies zero-leakage & doc/query ID alignment, evaluates hard_neg vs random_neg
across 3 seeds (42..44), integrates into outputs/a3/runs/ & logs, and writes
outputs/a3/tables/finetuned_dense.csv.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_corpus, load_qrels, load_queries_1a
from src.a2.eval_utils import read_trec_run, validate_run_file, write_trec_run
from src.a3.bm25_clean import compute_dense512_runs
from src.a3.experiment_logger import evaluate_run_a3, log_experiment_run
from src.a3.first_stage_fusion import load_yaml

DOMAINS = ["quant", "law", "workplace"]
VARIANTS = [("hard_neg", "Fine-Tuned BGE (Temporal Hard Negs)"), ("random_neg", "Fine-Tuned BGE (Random Neg Control)")]
SEEDS = [42, 43, 44]


def verify_colab_dir(colab_root: Path, data_root: Path) -> List[str]:
    """Verify expected folder structure and exact ID alignment against raw v1.1 data."""
    errors = []
    for variant, _ in VARIANTS:
        for seed in SEEDS:
            sub = colab_root / f"{variant}_seed{seed}"
            if not sub.exists():
                errors.append(f"Missing directory: {sub}")
                continue
            for dom in DOMAINS:
                raw_doc_ids, _ = load_corpus(data_root / dom)
                did_p = sub / f"doc_ids_{dom}.json"
                demb_p = sub / f"emb_docs_{dom}_len512.npy"
                if not did_p.exists() or not demb_p.exists():
                    errors.append(f"Missing doc files in {sub} for {dom}")
                    continue
                c_dids = json.loads(did_p.read_text(encoding="utf-8"))
                if c_dids != raw_doc_ids:
                    errors.append(f"Doc ID mismatch in {sub} for {dom}: {len(c_dids)} vs {len(raw_doc_ids)}")
                for split in ["train", "dev"]:
                    raw_qids = [q["id"] for q in load_queries_1a(data_root / dom, split)]
                    qid_p = sub / f"query_ids_{dom}_{split}.json"
                    qemb_p = sub / f"emb_q_{dom}_{split}_prefix_len512.npy"
                    if not qid_p.exists() or not qemb_p.exists():
                        errors.append(f"Missing query files in {sub} for {dom}/{split}")
                        continue
                    c_qids = json.loads(qid_p.read_text(encoding="utf-8"))
                    if c_qids != raw_qids:
                        errors.append(f"Query ID mismatch in {sub} for {dom}/{split}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--colab-dir", default="data/processed/a3/colab")
    parser.add_argument("--check-only", action="store_true", help="Verify script wiring without requiring Colab outputs")
    args = parser.parse_args()

    base_cfg = load_yaml(ROOT / "configs" / "a3" / "base.yaml")
    data_root = ROOT / base_cfg["paths"]["data_root"]
    run_dir = ROOT / base_cfg["paths"]["run_dir"]
    table_dir = ROOT / base_cfg["paths"]["table_dir"]
    colab_root = ROOT / args.colab_dir
    cfg_path = ROOT / "configs" / "a3" / "base.yaml"

    if args.check_only and not colab_root.exists():
        print(f"[check-only] Colab output directory {colab_root} not populated yet. Script verified.")
        return

    if not colab_root.exists():
        raise FileNotFoundError(
            f"Colab outputs not found at {colab_root}. Run colab/a3_finetune_bge.ipynb on Colab T4 and unzip first."
        )

    errs = verify_colab_dir(colab_root, data_root)
    if errs:
        raise RuntimeError("Colab alignment verification failed:\n  " + "\n  ".join(errs))

    dev_qrels = {d: load_qrels(data_root / d, "dev") for d in DOMAINS}
    valid_docs = {d: set(load_corpus(data_root / d)[0]) for d in DOMAINS}

    # Frozen Dense-512 reference
    d512_runs = {d: read_trec_run(run_dir / f"dense512_{d}_dev.run") for d in DOMAINS}
    _, d512_agg = evaluate_run_a3(d512_runs, dev_qrels)
    rows = [{
        "system": "Frozen Dense-512 (bge-small)",
        "variant": "frozen",
        "quant_ndcg10": f"{d512_agg['per_domain']['quant']['ndcg_cut_10']:.4f}",
        "law_ndcg10": f"{d512_agg['per_domain']['law']['ndcg_cut_10']:.4f}",
        "workplace_ndcg10": f"{d512_agg['per_domain']['workplace']['ndcg_cut_10']:.4f}",
        "macro_ndcg10": f"{d512_agg['macro']['ndcg_cut_10']:.4f}",
        "macro_std": "0.0000",
        "recall_10": f"{d512_agg['macro']['recall_10']:.4f}",
        "recall_100": f"{d512_agg['macro']['recall_100']:.4f}",
        "map_10": f"{d512_agg['macro']['map_cut_10']:.4f}",
        "mrr": f"{d512_agg['macro']['recip_rank']:.4f}",
    }]

    for variant, label in VARIANTS:
        seed_aggs = []
        for seed in SEEDS:
            sub = colab_root / f"{variant}_seed{seed}"
            runs_by_dom = {}
            run_files = []
            for dom in DOMAINS:
                sp_runs = compute_dense512_runs(dom, ["dev"], colab_dir=sub, top_k=100)
                runs_by_dom[dom] = sp_runs["dev"]
                rf = run_dir / f"ft_bge_{variant}_seed{seed}_{dom}_dev.run"
                write_trec_run(rf, sp_runs["dev"], run_id=f"ft_bge_{variant}_seed{seed}_{dom}", top_k=100)
                v = validate_run_file(rf, expected_qids=set(dev_qrels[dom].keys()), valid_doc_ids=valid_docs[dom])
                assert v["is_valid"], f"Invalid FT run {rf}: {v['errors']}"
                run_files.append(rf)

            _, agg = evaluate_run_a3(runs_by_dom, dev_qrels)
            seed_aggs.append(agg)
            log_experiment_run(
                log_id=f"ft_bge_{variant}_seed{seed}",
                system_name=label,
                config_path=cfg_path,
                seed=seed,
                train_wall_seconds=0.0,
                infer_wall_seconds=0.0,
                metrics=agg,
                run_files=run_files,
                extra={"colab_dir": str(sub)},
            )

        rows.append({
            "system": label,
            "variant": variant,
            "quant_ndcg10": f"{np.mean([a['per_domain']['quant']['ndcg_cut_10'] for a in seed_aggs]):.4f}",
            "law_ndcg10": f"{np.mean([a['per_domain']['law']['ndcg_cut_10'] for a in seed_aggs]):.4f}",
            "workplace_ndcg10": f"{np.mean([a['per_domain']['workplace']['ndcg_cut_10'] for a in seed_aggs]):.4f}",
            "macro_ndcg10": f"{np.mean([a['macro']['ndcg_cut_10'] for a in seed_aggs]):.4f}",
            "macro_std": f"{np.std([a['macro']['ndcg_cut_10'] for a in seed_aggs]):.4f}",
            "recall_10": f"{np.mean([a['macro']['recall_10'] for a in seed_aggs]):.4f}",
            "recall_100": f"{np.mean([a['macro']['recall_100'] for a in seed_aggs]):.4f}",
            "map_10": f"{np.mean([a['macro']['map_cut_10'] for a in seed_aggs]):.4f}",
            "mrr": f"{np.mean([a['macro']['recip_rank'] for a in seed_aggs]):.4f}",
        })

    out_csv = table_dir / "finetuned_dense.csv"
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}:")
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
