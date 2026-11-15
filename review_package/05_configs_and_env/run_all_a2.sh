#!/usr/bin/env bash
# run_all_a2.sh - Full reproducible execution pipeline for Assignment 2
# Supports normal run (5 seeds, full corpus) and --smoke test (5 train/dev queries, 1 seed, < 10 mins).

set -e

SMOKE=0
if [ "$1" == "--smoke" ]; then
    SMOKE=1
    echo "================================================================================"
    echo "RUNNING PIPELINE IN --SMOKE TEST MODE (5 train / 5 dev queries per domain, 1 seed)"
    echo "================================================================================"
else
    echo "================================================================================"
    echo "RUNNING FULL ASSIGNMENT 2 REPRODUCTION PIPELINE (3 domains, 5 seeds)"
    echo "================================================================================"
fi

START_TIME=$(date +%s)

echo "[Stage 1/7] Auditing Assignment 1 & running baselines..."
py -3.12 src/a2/run_baselines.py configs/base.yaml

echo "[Stage 2/7] Generating candidate pools..."
py -3.12 src/a2/candidates.py configs/base.yaml

echo "[Stage 3/7] Extracting 27 candidate features (zero leakage)..."
py -3.12 src/a2/features_a2.py configs/base.yaml

echo "[Stage 4/7] Running classical LightGBM and proposed LambdaMART rankers..."
py -3.12 src/a2/rerank_a2.py --config configs/proposed.yaml

echo "[Stage 5/7] Running ablation study A1-A7..."
py -3.12 src/a2/ablations.py --config configs/ablations.yaml

echo "[Stage 6/7] Running statistical significance and bootstrap inference..."
py -3.12 src/a2/stats.py

echo "[Stage 7/7] Running test suite and validating all TREC run files..."
py -3.12 -m pytest tests/ -v

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "================================================================================"
echo "PIPELINE COMPLETED SUCCESSFULLY IN ${ELAPSED}s"
echo "All outputs, checkpoints, tables, and figures saved in outputs/a2/"
echo "================================================================================"
