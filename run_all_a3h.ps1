# run_all_a3h.ps1 - A3 (hybrid) pipeline, in the order of README_A3.md.
# A step is skipped when its sentinel output exists; -Force re-runs every step.
# The selection is frozen (b7e9f0c): this script never runs `selection --freeze`.
# Step 3 (cross-encoder scores) runs on a Colab T4: the script pauses there if the scores are missing.
param([switch]$Force)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$PY = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

function Invoke-Step([string]$Label, [string]$Sentinel, [string[]]$PyArgs) {
    if (-not $Force -and (Test-Path $Sentinel)) { Write-Host "[skip] $Label ($Sentinel exists)"; return }
    Write-Host "[run ] $Label"
    & $PY @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "step failed: $Label" }
}

if (-not (Test-Path "data\processed\a2\features_dev.parquet")) {
    Write-Host "Step 1 missing: build the A2 pools and features first (run_all_a2.ps1 steps 1-3; needs the data in data\raw\)."
    exit 1
}
Write-Host "[ok  ] 1 A2 candidate pools and features"

Invoke-Step "2 cross-encoder inputs" "data\processed\a3h\ce\ce_inputs.zip" @("-m", "src.a3.ce_inputs", "build")

if (-not (Test-Path "data\processed\a3h\ce\ce_scores.parquet")) {
    Write-Host ""
    Write-Host "PAUSE (step 3): score data\processed\a3h\ce\ce_inputs.zip on a Colab T4 GPU (colab\README_a3h_ce.md),"
    Write-Host "unzip ce_scores.zip into data\processed\a3h\ce\, then run this script again."
    exit 2
}
& $PY -m src.a3.ce_inputs verify
if ($LASTEXITCODE -ne 0) { throw "cross-encoder score check failed" }

foreach ($e in "cv_ref_bm25", "cv_ref_bm25_clean", "cv_ref_tfidf", "cv_ref_dense256", "cv_ref_dense512") {
    Invoke-Step "4 corrected CV: $e" "outputs\a3\cv\cv_summary.csv" @("-m", "src.a3.experiments", "--config", "configs/a3/hybrid/$e.yaml")
}
foreach ($e in "cv_a2_grid", "cv_c1_c3", "cv_c2", "cv_c4", "cv_c5") {
    Invoke-Step "4 corrected CV: $e" "outputs\a3\cv\$e.csv" @("-m", "src.a3.experiments", "--config", "configs/a3/hybrid/$e.yaml")
}

if (-not (Test-Path "outputs\a3\selection\selection.json")) { throw "selection.json missing: the frozen selection must come from git (b7e9f0c)" }
Write-Host "[ok  ] 5 selection (frozen at b7e9f0c; not re-run)"
Invoke-Step "5b selection addendum"    "outputs\a3\selection\addendum_c1_gridbest.json"  @("-m", "src.a3.selection_addendum")
Invoke-Step "6 nested CV"              "outputs\a3\selection\nested_cv.csv"              @("-m", "src.a3.nested_cv")
Invoke-Step "7 single dev evaluation"  "outputs\a3\dev\per_query.csv"                    @("-m", "src.a3.dev_eval")
Invoke-Step "8 results and statistics" "outputs\a3\hybrid\results\main_table.csv"        @("-m", "src.a3.results_a3h")
Invoke-Step "9 ablations"              "outputs\a3\ablations\dev_per_query.csv"          @("-m", "src.a3.ablations_a3h")
Invoke-Step "9b ablation tables"       "outputs\a3\hybrid\results\ablation_table.csv"    @("-m", "src.a3.ablation_interp_a3h")
Invoke-Step "10 error analysis"        "outputs\a3\hybrid\errors\error_labels.csv"       @("-m", "src.a3.error_analysis_a3h")
Invoke-Step "10b manual-label summary" "outputs\a3\hybrid\errors\manual_summary.csv"     @("-m", "src.a3.manual_labels_a3h")
Invoke-Step "10c same-thread census"   "outputs\a3\hybrid\errors\thread_sensitivity.csv" @("-m", "src.a3.thread_docs_a3h")
Invoke-Step "11 external comparison"   "outputs\a3\hybrid\results\external_comparison.csv" @("-m", "src.a3.comparison_a3h")
Invoke-Step "11b efficiency"           "outputs\a3\hybrid\results\efficiency.csv"        @("-m", "src.a3.efficiency_a3h")
Invoke-Step "12 figures"               "outputs\a3\hybrid\figures\fig_pipeline.pdf"      @("-m", "src.a3.make_figures_a3h")

Write-Host "[run ] 12b macros, tables and Overleaf zips (always regenerated)"
& $PY -m src.a3.make_overleaf_zip; if ($LASTEXITCODE -ne 0) { throw "make_overleaf_zip failed" }
Write-Host "[run ] 13 checks"
& $PY -m src.a3.predict_final --check-dev; if ($LASTEXITCODE -ne 0) { throw "predict_final --check-dev failed" }
& $PY -m src.a3.consistency_check;        if ($LASTEXITCODE -ne 0) { throw "consistency_check failed" }
& $PY -m pytest -q tests;                 if ($LASTEXITCODE -ne 0) { throw "pytest failed" }
Write-Host "Done."
