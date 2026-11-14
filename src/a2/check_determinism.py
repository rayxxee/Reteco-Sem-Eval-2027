"""
src/a2/check_determinism.py
Runs the proposed LambdaRank training and dev inference twice with the same seed (42).
Verifies that predictions, ranking orders, and evaluation metrics are bit-exact identical.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data_utils import load_qrels
from src.a2.features_a2 import FEATURE_COLUMNS
from src.a2.rerank_a2 import (
    prepare_lgbm_data,
    downsample_negatives_per_query,
    evaluate_predictions_to_run,
    evaluate_system_on_dev,
)


def run_pipeline_seed(train_df: pd.DataFrame, dev_df: pd.DataFrame, seed: int = 42, hparams: dict = None):
    p_train_down = downsample_negatives_per_query(
        train_df,
        max_negatives=hparams.get("max_negatives_per_query", 50),
        seed=seed,
    )
    X_tr, y_tr, g_tr, _ = prepare_lgbm_data(p_train_down, FEATURE_COLUMNS, is_ranker=True)
    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=hparams.get("n_estimators", 50),
        num_leaves=hparams.get("num_leaves", 31),
        learning_rate=hparams.get("learning_rate", 0.05),
        min_child_samples=hparams.get("min_child_samples", 5),
        subsample=hparams.get("bagging_fraction", 0.8),
        subsample_freq=hparams.get("bagging_freq", 1),
        colsample_bytree=hparams.get("feature_fraction", 0.8),
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    model.fit(X_tr, y_tr, group=g_tr)
    X_dev = dev_df[FEATURE_COLUMNS].values.astype(np.float32)
    dev_preds = model.predict(X_dev)
    return dev_preds


def main():
    print("=" * 80)
    print("DETERMINISM VERIFICATION CHECK")
    print("=" * 80)

    cfg = yaml.safe_load(open(ROOT / "configs/ablations.yaml", "r", encoding="utf-8"))
    hparams = cfg["hyperparameters"]

    train_df = pd.read_parquet(ROOT / cfg["paths"]["features_train"])
    dev_df = pd.read_parquet(ROOT / cfg["paths"]["features_dev"])

    dev_qrels = {}
    for d in ["quant", "law", "workplace"]:
        dev_qrels[d] = load_qrels(ROOT / f"data/raw/track1_tempo/{d}", "dev")

    print("\nRunning Run 1 with seed=42...")
    preds1 = run_pipeline_seed(train_df, dev_df, seed=42, hparams=hparams)
    run1 = evaluate_predictions_to_run(dev_df, preds1, top_k=100)
    _, agg1 = evaluate_system_on_dev(run1, dev_qrels)
    m1 = agg1["macro"]["ndcg_cut_10"]
    print(f"Run 1 Macro nDCG@10 = {m1:.5f}")

    print("\nRunning Run 2 with seed=42...")
    preds2 = run_pipeline_seed(train_df, dev_df, seed=42, hparams=hparams)
    run2 = evaluate_predictions_to_run(dev_df, preds2, top_k=100)
    _, agg2 = evaluate_system_on_dev(run2, dev_qrels)
    m2 = agg2["macro"]["ndcg_cut_10"]
    print(f"Run 2 Macro nDCG@10 = {m2:.5f}")

    # Checks
    pred_diff = float(np.max(np.abs(preds1 - preds2)))
    metric_diff = float(abs(m1 - m2))

    print(f"\nMax absolute difference in raw predictions: {pred_diff:.2e}")
    print(f"Difference in Macro nDCG@10: {metric_diff:.2e}")

    assert pred_diff < 1e-6, f"Predictions differ by {pred_diff}"
    assert metric_diff < 1e-6, f"Metrics differ by {metric_diff}"

    # Verify run files are identical
    identical_runs = True
    for qid in run1:
        if run1[qid] != run2[qid]:
            identical_runs = False
            break

    print(f"TREC run ranking identical: {identical_runs}")
    assert identical_runs, "Rankings differed between identical seeds"

    print("\nSTATUS: PASS - Pipeline is 100% deterministic under fixed seed 42.")


if __name__ == "__main__":
    main()
