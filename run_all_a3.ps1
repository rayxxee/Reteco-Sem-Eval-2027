# run_all_a3.ps1 - Windows PowerShell reproduction pipeline for Assignment 3
param (
    [switch]$Smoke
)

$ErrorActionPreference = "Stop"
$StartTime = Get-Date

if ($Smoke) {
    Write-Host "================================================================================" -ForegroundColor Cyan
    Write-Host "RUNNING A3 PIPELINE IN -Smoke MODE (Fast verification on CPU)" -ForegroundColor Cyan
    Write-Host "================================================================================" -ForegroundColor Cyan
} else {
    Write-Host "================================================================================" -ForegroundColor Green
    Write-Host "RUNNING FULL ASSIGNMENT 3 PIPELINE (3 domains, 5 seeds)" -ForegroundColor Green
    Write-Host "================================================================================" -ForegroundColor Green
}

Write-Host "`n[Stage 1/3] BM25 sanity check and BM25-Clean pools..." -ForegroundColor Yellow
if ($Smoke -and (Test-Path "outputs/a3/bm25_sanity.md") -and (Test-Path "data/processed/a3/candidates_clean512_dev.parquet")) {
    Write-Host "  -Smoke: reusing cached BM25 sanity & Clean-Union-512 pools." -ForegroundColor Gray
} else {
    py -3.12 src/a3/bm25_sanity.py
    py -3.12 src/a3/bm25_clean.py
}

Write-Host "`n[Stage 2/3] First-stage fusion & small-N reranker CV..." -ForegroundColor Yellow
if ($Smoke) {
    py -3.12 src/a3/first_stage_fusion.py --config configs/a3/first_stage_fusion.yaml --smoke
} else {
    py -3.12 src/a3/first_stage_fusion.py --config configs/a3/first_stage_fusion.yaml
}

Write-Host "`n[Stage 3/3] Running pytest verification & TREC run validation..." -ForegroundColor Yellow
py -3.12 -m pytest tests/ -v

$Elapsed = [math]::Round(((Get-Date) - $StartTime).TotalSeconds, 1)
Write-Host "`n================================================================================" -ForegroundColor Green
Write-Host "A3 PIPELINE COMPLETED SUCCESSFULLY IN ${Elapsed}s" -ForegroundColor Green
Write-Host "Outputs saved in outputs/a3/ (runs, checkpoints, logs, tables, figures, predictions)" -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Green
