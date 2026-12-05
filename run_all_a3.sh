#!/usr/bin/env bash
# run_all_a3.sh - Reproducible execution pipeline for Assignment 3
set -e

SMOKE=0
if [ "$1" = "--smoke" ]; then
    SMOKE=1
    echo "================================================================================"
    echo "RUNNING A3 PIPELINE IN --smoke MODE (Fast verification on CPU)"
    echo "================================================================================"
else
    echo "================================================================================"
    echo "RUNNING FULL ASSIGNMENT 3 PIPELINE (3 domains, 5 seeds)"
    echo "================================================================================"
fi

START_TIME=$(date +%s)

echo "[Stage 1/3] BM25 sanity check and BM25-Clean pools..."
if [ "$SMOKE" -eq 1 ] && [ -f "outputs/a3/bm25_sanity.md" ] && [ -f "data/processed/a3/candidates_clean512_dev.parquet" ]; then
    echo "  --smoke: reusing cached BM25 sanity & Clean-Union-512 pools."
else
    py -3.12 src/a3/bm25_sanity.py
    py -3.12 src/a3/bm25_clean.py
fi

echo "[Stage 2/3] First-stage fusion & small-N reranker CV..."
if [ "$SMOKE" -eq 1 ]; then
    py -3.12 src/a3/first_stage_fusion.py --config configs/a3/first_stage_fusion.yaml --smoke
else
    py -3.12 src/a3/first_stage_fusion.py --config configs/a3/first_stage_fusion.yaml
fi

echo "[Stage 3/3] Running pytest verification & TREC run validation..."
py -3.12 -m pytest tests/ -v

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "================================================================================"
echo "A3 PIPELINE COMPLETED SUCCESSFULLY IN ${ELAPSED}s"
echo "Outputs saved in outputs/a3/"
echo "================================================================================"
