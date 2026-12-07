"""
src/a3/efficiency_a3h.py
Phase 6 efficiency / trade-off measurements. Median of >= 5 repeats; hardware from env/system_info.txt.

Measured locally (CPU, 4 physical / 8 logical cores): reranker training time (full train), per-query
reranking latency (LightGBM predict / interpolation over the union pool), model size, peak RAM.
Cross-encoder cost: from the Colab T4 run (outputs/a3/ce/ce_scores_meta.json).
Not measurable locally (no torch): dense query/corpus encoding -> TODO(human).

    python -m src.a3.efficiency_a3h -> outputs/a3/hybrid/results/efficiency.csv
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import psutil

from src.a2.features_a2 import FEATURE_COLUMNS
from src.a3 import candidates as C
from src.a3.core import ROOT
from src.a3.dev_eval import load_dev_pool, load_train_pool

OUT = ROOT / "outputs" / "a3" / "hybrid" / "results"
REPS = 7


def med(fn, reps=REPS):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def ce_params(name):
    try:
        from huggingface_hub import model_info
        info = model_info(name, files_metadata=False)
        st = getattr(info, "safetensors", None)
        return int(st.total) if st is not None else None
    except Exception:  # noqa: BLE001
        return None


def main():
    tr, dv = load_train_pool(), load_dev_pool()
    meta = json.loads((ROOT / "outputs/a3/ce/ce_scores_meta.json").read_text(encoding="utf-8"))
    pool_per_q = float(dv.groupby("query_id").size().mean())
    queries = [g for _, g in dv.groupby("query_id")]
    rows = []
    specs = {"S5": (FEATURE_COLUMNS, {"n_estimators": 50, "num_leaves": 31, "max_negatives": 50}),
             "C4": (FEATURE_COLUMNS + C.ce_cols(["minilm"]), {"n_estimators": 50, "num_leaves": 15, "max_negatives": 25})}
    for name, (feats, cfg) in specs.items():
        train_s = med(lambda: C._system_feats(cfg, feats).fit(tr, seed=42, fold=0), reps=5)
        m = C._system_feats(cfg, feats).fit(tr, seed=42, fold=0)
        per_q = med(lambda: [m.predict(q) for q in queries]) / len(queries)
        b = m.model.booster_
        size = len(b.model_to_string().encode())
        n_leaves = int(sum(t["num_leaves"] for t in b.dump_model()["tree_info"]))
        rows.append({"system": name, "stage": "LightGBM rerank (union pool)", "hardware": "CPU",
                     "train_s_full": train_s, "latency_ms_per_query": per_q * 1000, "model_bytes": size,
                     "trainable_params": n_leaves, "params_note": "number of leaf values"})
    mix = med(lambda: [C.mix(q, 0.3, q.ce_minilm.to_numpy()) for q in queries]) / len(queries)
    rows.append({"system": "Proposed (final)", "stage": "interpolation (union pool)", "hardware": "CPU",
                 "train_s_full": 0.0, "latency_ms_per_query": mix * 1000, "model_bytes": 0, "trainable_params": 0,
                 "params_note": "alpha only (chosen by CV)"})
    for key, name in meta["models"].items():
        t = meta["timing"][key]
        rows.append({"system": f"cross-encoder {key}", "stage": "CE scoring", "hardware": f"Colab {meta['gpu']}",
                     "train_s_full": 0.0,
                     "latency_ms_per_query": t["ms_per_pair_single_query_median"] * pool_per_q,
                     "latency_ms_per_query_dense100": t["ms_per_pair_single_query_median"] * 100,
                     "ms_per_pair": t["ms_per_pair"], "model_bytes": None, "trainable_params": ce_params(name),
                     "params_note": "frozen pretrained (HF safetensors metadata)"})
    rows.append({"system": "Dense-256 (bge-small)", "stage": "query encoding + corpus index", "hardware": "n/a",
                 "params_note": "TODO(human): not measurable locally without torch", "trainable_params": ce_params("BAAI/bge-small-en-v1.5")})
    df = pd.DataFrame(rows)
    df["peak_ram_mb_process"] = round(psutil.Process().memory_info().peak_wset / 2**20, 1) \
        if hasattr(psutil.Process().memory_info(), "peak_wset") else None
    df["pool_pairs_per_query"] = pool_per_q
    df.to_csv(OUT / "efficiency.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
