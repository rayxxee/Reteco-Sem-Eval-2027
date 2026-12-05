#!/usr/bin/env python3
"""
colab/run_bge_reranker_gpu.py
Scores dev (1,600 pairs) and train (3,650 pairs) with BAAI/bge-reranker-base
on Colab GPU and writes parquet + timing JSON files matching src/a3/cross_encoder.py.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import CrossEncoder


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev_name = torch.cuda.get_device_name(0)
    print(f"GPU: {dev_name}")

    df_all = pd.read_parquet("/content/ce_pairs_top50.parquet")
    t0 = time.perf_counter()
    model = CrossEncoder("BAAI/bge-reranker-base", max_length=512, device="cuda")
    t_load = time.perf_counter() - t0

    for split in ["dev", "train"]:
        sub = df_all[df_all["split"] == split].reset_index(drop=True)
        pairs = list(zip(sub["query_text"].tolist(), sub["doc_text"].tolist()))
        n_queries = int(sub["query_id"].nunique())
        n_pairs = len(sub)

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.amp.autocast("cuda"):
            scores = model.predict(pairs, batch_size=64, show_progress_bar=False)
        torch.cuda.synchronize()
        t_infer = time.perf_counter() - t1

        out_df = sub[["domain", "query_id", "doc_id", "dense_rank", "dense_score", "label"]].copy()
        out_df["ce_score"] = np.asarray(scores, dtype=np.float32).ravel()
        out_df.to_parquet(f"/content/bge_reranker_{split}_top50.parquet", index=False)

        timing = {
            "slug": "bge_reranker",
            "hf_name": "BAAI/bge-reranker-base",
            "split": split,
            "n_queries": n_queries,
            "n_pairs": n_pairs,
            "batch_size": 64,
            "max_length": 512,
            "hardware": dev_name,
            "load_seconds": round(float(t_load), 3),
            "total_cpu_seconds": round(float(t_infer), 3),
            "latency_ms_per_query": round(float(t_infer * 1000.0 / max(n_queries, 1)), 2),
            "ms_per_pair": round(float(t_infer * 1000.0 / max(n_pairs, 1)), 2),
        }
        Path(f"/content/bge_reranker_{split}_timing.json").write_text(
            json.dumps(timing, indent=2), encoding="utf-8"
        )
        print(f"  [{split}] {n_pairs} pairs in {t_infer:.2f}s ({timing['latency_ms_per_query']:.1f} ms/query)")


if __name__ == "__main__":
    main()
