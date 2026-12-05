#!/usr/bin/env bash
# run_all_a3.sh - Reproducible execution pipeline for Assignment 3
set -e

SMOKE=0
if [ "$1" = "--smoke" ]; then
    SMOKE=1
    echo "================================================================================"
    echo "RUNNING A3 PIPELINE IN --smoke MODE (Fast end-to-end verification on CPU)"
    echo "================================================================================"
else
    echo "================================================================================"
    echo "RUNNING FULL ASSIGNMENT 3 PIPELINE (3 primary + 6 scaled domains, 5 seeds)"
    echo "================================================================================"
fi

START_TIME=$(date +%s)
PY=${PYTHON:-python3}
if command -v py >/dev/null 2>&1; then
    PY="py -3.12"
fi

echo "[Stage 1/5] BM25 sanity audit & BM25-Clean candidate pools..."
if [ "$SMOKE" -eq 1 ] && [ -f "outputs/a3/bm25_sanity.md" ] && [ -f "data/processed/a3/candidates_clean512_dev.parquet" ]; then
    echo "  --smoke: reusing cached BM25 sanity & Clean-Union-512 pools."
else
    $PY src/a3/bm25_sanity.py
    $PY src/a3/bm25_clean.py
fi

echo "[Stage 2/5] First-stage fusion, temporal parse, CE, and contrastive FT eval..."
if [ "$SMOKE" -eq 1 ] && [ -f "outputs/a3/tables/main_results_a3.csv" ] && [ -f "outputs/a3/tables/ablations_a3.csv" ]; then
    echo "  --smoke: reusing cached heavy CE/FT/CV feature & model artifacts."
else
    $PY src/a3/first_stage_fusion.py --config configs/a3/first_stage_fusion.yaml
    $PY src/a3/temporal_decomposition.py
    $PY src/a3/cross_encoder.py
    $PY src/a3/eval_finetuned_dense.py
    $PY src/a3/run_final_suite.py
    $PY src/a3/run_ablations.py
fi

echo "[Stage 3/5] 6-domain scaling, significance tests, and error analysis..."
$PY src/a3/eval_13domains.py
$PY src/a3/stats.py
$PY src/a3/error_analysis.py

echo "[Stage 4/5] External comparisons, figures, booktabs tables, and numbers.tex..."
$PY src/a3/build_comparisons.py
$PY src/a3/generate_figures_and_tables.py

echo "[Stage 5/5] Running full pytest verification & TREC run validation..."
$PY -m pytest tests/ -v

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "================================================================================"
echo "A3 PIPELINE COMPLETED SUCCESSFULLY IN ${ELAPSED}s"
echo "Outputs saved in outputs/a3/ and report/a3/"
echo "================================================================================"
