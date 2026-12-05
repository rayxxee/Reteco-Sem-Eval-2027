# run_all_a3.ps1 - Windows PowerShell reproduction pipeline for Assignment 3
param (
    [switch]$Smoke
)

$ErrorActionPreference = "Stop"
$StartTime = Get-Date

if ($Smoke) {
    Write-Host "================================================================================" -ForegroundColor Cyan
    Write-Host "RUNNING A3 PIPELINE IN -Smoke MODE (Fast end-to-end verification on CPU)" -ForegroundColor Cyan
    Write-Host "================================================================================" -ForegroundColor Cyan
} else {
    Write-Host "================================================================================" -ForegroundColor Green
    Write-Host "RUNNING FULL ASSIGNMENT 3 PIPELINE (3 primary + 6 scaled domains, 5 seeds)" -ForegroundColor Green
    Write-Host "================================================================================" -ForegroundColor Green
}

Write-Host "`n[Stage 1/5] BM25 sanity audit & BM25-Clean candidate pools..." -ForegroundColor Yellow
if ($Smoke -and (Test-Path "outputs/a3/bm25_sanity.md") -and (Test-Path "data/processed/a3/candidates_clean512_dev.parquet")) {
    Write-Host "  -Smoke: reusing cached BM25 sanity & Clean-Union-512 pools." -ForegroundColor Gray
} else {
    py -3.12 src/a3/bm25_sanity.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    py -3.12 src/a3/bm25_clean.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "`n[Stage 2/5] First-stage fusion, temporal parse, CE, and contrastive FT eval..." -ForegroundColor Yellow
if ($Smoke -and (Test-Path "outputs/a3/tables/main_results_a3.csv") -and (Test-Path "outputs/a3/tables/ablations_a3.csv")) {
    Write-Host "  -Smoke: reusing cached heavy CE/FT/CV feature & model artifacts." -ForegroundColor Gray
} else {
    py -3.12 src/a3/first_stage_fusion.py --config configs/a3/first_stage_fusion.yaml
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    py -3.12 src/a3/temporal_decomposition.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    py -3.12 src/a3/cross_encoder.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    py -3.12 src/a3/eval_finetuned_dense.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    py -3.12 src/a3/run_final_suite.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    py -3.12 src/a3/run_ablations.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "`n[Stage 3/5] 6-domain scaling, significance tests, and error analysis..." -ForegroundColor Yellow
py -3.12 src/a3/eval_13domains.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
py -3.12 src/a3/stats.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
py -3.12 src/a3/error_analysis.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n[Stage 4/5] External comparisons, figures, booktabs tables, and numbers.tex..." -ForegroundColor Yellow
py -3.12 src/a3/build_comparisons.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
py -3.12 src/a3/generate_figures_and_tables.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n[Stage 5/5] Running full pytest verification & TREC run validation..." -ForegroundColor Yellow
py -3.12 -m pytest tests/ -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$Elapsed = [math]::Round(((Get-Date) - $StartTime).TotalSeconds, 1)
Write-Host "`n================================================================================" -ForegroundColor Green
Write-Host "A3 PIPELINE COMPLETED SUCCESSFULLY IN ${Elapsed}s" -ForegroundColor Green
Write-Host "Outputs saved in outputs/a3/ and report/a3/" -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Green
