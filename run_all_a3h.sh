#!/usr/bin/env bash
# run_all_a3h.sh - A3 (hybrid) pipeline, in the order of README_A3.md.
# A step is skipped when its sentinel output exists; --force re-runs every step.
# The selection is frozen (b7e9f0c): this script never runs `selection --freeze`.
# Step 3 (cross-encoder scores) runs on a Colab T4: the script pauses there if the scores are missing.
set -euo pipefail
cd "$(dirname "$0")"

FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=${PYTHON:-python3}; fi

step() {  # step <label> <sentinel> <command...>
    local label=$1 sentinel=$2; shift 2
    if [ "$FORCE" -eq 0 ] && [ -e "$sentinel" ]; then
        echo "[skip] $label ($sentinel exists)"
        return
    fi
    echo "[run ] $label"
    "$@"
}

if [ ! -f data/processed/a2/features_dev.parquet ]; then
    echo "Step 1 missing: build the A2 pools and features first (run_all_a2.sh steps 1-3; needs the data in data/raw/)."
    exit 1
fi
echo "[ok  ] 1 A2 candidate pools and features"

step "2 cross-encoder inputs" data/processed/a3h/ce/ce_inputs.zip $PY -m src.a3.ce_inputs build

if [ ! -f data/processed/a3h/ce/ce_scores.parquet ]; then
    echo
    echo "PAUSE (step 3): score data/processed/a3h/ce/ce_inputs.zip on a Colab T4 GPU (colab/README_a3h_ce.md),"
    echo "unzip ce_scores.zip into data/processed/a3h/ce/, then run this script again."
    exit 2
fi
$PY -m src.a3.ce_inputs verify

for e in cv_ref_bm25 cv_ref_bm25_clean cv_ref_tfidf cv_ref_dense256 cv_ref_dense512; do
    step "4 corrected CV: $e" outputs/a3/cv/cv_summary.csv $PY -m src.a3.experiments --config configs/a3/hybrid/$e.yaml
done
for e in cv_a2_grid cv_c1_c3 cv_c2 cv_c4 cv_c5; do
    step "4 corrected CV: $e" outputs/a3/cv/$e.csv $PY -m src.a3.experiments --config configs/a3/hybrid/$e.yaml
done

[ -f outputs/a3/selection/selection.json ] || { echo "selection.json missing: the frozen selection must come from git (b7e9f0c)"; exit 1; }
echo "[ok  ] 5 selection (frozen at b7e9f0c; not re-run)"
step "5b selection addendum"    outputs/a3/selection/addendum_c1_gridbest.json $PY -m src.a3.selection_addendum
step "6 nested CV"              outputs/a3/selection/nested_cv.csv              $PY -m src.a3.nested_cv
step "7 single dev evaluation"  outputs/a3/dev/per_query.csv                    $PY -m src.a3.dev_eval
step "8 results and statistics" outputs/a3/hybrid/results/main_table.csv        $PY -m src.a3.results_a3h
step "9 ablations"              outputs/a3/ablations/dev_per_query.csv          $PY -m src.a3.ablations_a3h
step "9b ablation tables"       outputs/a3/hybrid/results/ablation_table.csv    $PY -m src.a3.ablation_interp_a3h
step "10 error analysis"        outputs/a3/hybrid/errors/error_labels.csv       $PY -m src.a3.error_analysis_a3h
step "10b manual-label summary" outputs/a3/hybrid/errors/manual_summary.csv     $PY -m src.a3.manual_labels_a3h
step "10c same-thread census"   outputs/a3/hybrid/errors/thread_sensitivity.csv $PY -m src.a3.thread_docs_a3h
step "11 external comparison"   outputs/a3/hybrid/results/external_comparison.csv $PY -m src.a3.comparison_a3h
step "11b efficiency"           outputs/a3/hybrid/results/efficiency.csv        $PY -m src.a3.efficiency_a3h
step "12 figures"               outputs/a3/hybrid/figures/fig_pipeline.pdf      $PY -m src.a3.make_figures_a3h

echo "[run ] 12b macros, tables and Overleaf zips (always regenerated)"
$PY -m src.a3.make_overleaf_zip
echo "[run ] 13 checks"
$PY -m src.a3.predict_final --check-dev
$PY -m src.a3.consistency_check
$PY -m pytest -q tests
echo "Done."
