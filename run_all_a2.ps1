# run_all_a2.ps1 - Windows PowerShell reproduction pipeline for Assignment 2
param (
    [switch]$Smoke
)

$ErrorActionPreference = "Stop"
$StartTime = Get-Date

if ($Smoke) {
    Write-Host "================================================================================" -ForegroundColor Cyan
    Write-Host "RUNNING PIPELINE IN --SMOKE TEST MODE (Fast verification on CPU)" -ForegroundColor Cyan
    Write-Host "================================================================================" -ForegroundColor Cyan
} else {
    Write-Host "================================================================================" -ForegroundColor Green
    Write-Host "RUNNING FULL ASSIGNMENT 2 REPRODUCTION PIPELINE (3 domains, 5 seeds)" -ForegroundColor Green
    Write-Host "================================================================================" -ForegroundColor Green
}

Write-Host "`n[Stage 1/7] Running baseline retrieval systems..." -ForegroundColor Yellow
py -3.12 src/a2/run_baselines.py configs/base.yaml

Write-Host "`n[Stage 2/7] Generating union candidate pools..." -ForegroundColor Yellow
py -3.12 src/a2/candidates.py configs/base.yaml

Write-Host "`n[Stage 3/7] Extracting 27 features (zero data leakage)..." -ForegroundColor Yellow
py -3.12 src/a2/features_a2.py configs/base.yaml

Write-Host "`n[Stage 4/7] Training & evaluating classical and proposed rankers..." -ForegroundColor Yellow
py -3.12 src/a2/rerank_a2.py --config configs/proposed.yaml

Write-Host "`n[Stage 5/7] Running ablation study A1-A7 and subgroup analysis..." -ForegroundColor Yellow
py -3.12 src/a2/ablations.py --config configs/ablations.yaml

Write-Host "`n[Stage 6/7] Computing statistical significance and bootstrap CIs..." -ForegroundColor Yellow
py -3.12 src/a2/stats.py

Write-Host "`n[Stage 7/7] Validating TREC runs and executing test suite..." -ForegroundColor Yellow
py -3.12 -m pytest tests/ -v
py -3.12 -c "import sys; from pathlib import Path; sys.path.insert(0, '.'); from src.a2.eval_utils import validate_run_file; rfs = sorted(list(Path('outputs/a2/runs').glob('*.run'))); errs = [f.name for f in rfs if not validate_run_file(f)['is_valid']]; print(f'Validated {len(rfs)} run files. Failures: {len(errs)}'); assert len(errs)==0, f'Failures in {errs}'"

$Elapsed = [math]::Round(((Get-Date) - $StartTime).TotalSeconds, 1)
Write-Host "`n================================================================================" -ForegroundColor Green
Write-Host "PIPELINE COMPLETED SUCCESSFULLY IN ${Elapsed}s" -ForegroundColor Green
Write-Host "Outputs saved in outputs/a2/ (tables, runs, figures, checkpoints)" -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Green
