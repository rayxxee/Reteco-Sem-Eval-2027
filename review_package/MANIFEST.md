# Assignment 2 Review Package Manifest

**Generated Date**: 2026-11-15  
**Git Commit Hash**: `fe62c90`  
**Python Version**: 3.12.10 (MSC v.1942 64 bit AMD64, Windows 11)  
**Total Package Size**: 2.21 MB (2,312,970 bytes) across 89 files  

---

## 1. Package File Inventory

| Path | Size (KB) | Status | Description |
|---|---|---|---|
| `01_report/main_a2.pdf` | 234.9 KB | **FOUND** | Compiled LaTeX report (18 pages, Overleaf layout) |
| `02_results_tables/main_results.csv` | 0.7 KB | **FOUND** | Primary comparison table (Random, BM25, TF-IDF, Dense, Classical, Proposed) |
| `02_results_tables/ablations.csv` | 1.1 KB | **FOUND** | Ablation suite A1--A7 summary metrics and deltas |
| `02_results_tables/significance.csv` | 2.4 KB | **FOUND** | Permutation tests (10k), bootstrap CIs (10k), Holm-corrected p-values |
| `02_results_tables/candidate_recall.csv` | 0.7 KB | **FOUND** | Candidate pool sizes and gold document recall ceilings |
| `02_results_tables/trivial_baselines.csv` | 1.0 KB | **FOUND** | Random ranking (5 seeds) and length prior heuristics |
| `02_results_tables/subgroups.csv` | 0.6 KB | **FOUND** | Stratification by domain, query year presence, gold multiplicity, length |
| `02_results_tables/dataset_stats_recomputed.csv` | 0.4 KB | **FOUND** | Recomputed corpus and query statistics from raw data |
| `02_results_tables/rrf_fixed.csv` | 0.3 KB | **FOUND** | Corrected Reciprocal Rank Fusion baseline |
| `02_results_tables/baselines_all.csv` | 0.9 KB | **FOUND** | All verified baselines through Assignment 2 harness |
| `02_results_tables/assignment1_per_query.csv` | 4.5 KB | **FOUND** | Assignment 1 per-query scores for significance tests |
| `02_results_tables/ablation_per_query.csv` | 66.0 KB | **FOUND** | Per-query dev scores across all ablations and 5 seeds |
| `02_results_tables/cv_results_proposed.csv` | 0.6 KB | **FOUND** | 5-fold grouped cross-validation grid search results |
| `02_results_tables/proposed_feature_importances.csv` | 0.7 KB | **FOUND** | LightGBM feature gain and split rankings (27 features) |
| `03_notes_and_audit/audit_notes.md` | 5.3 KB | **FOUND** | Full discrepancy analysis between A1 report and raw data |
| `03_notes_and_audit/stats_notes.md` | 4.2 KB | **FOUND** | Plain-language statistical reading, Holm tests, power caveats |
| `03_notes_and_audit/preliminary_verification.md` | 9.2 KB | **FOUND** | Verification report with timings, retrieval samples, failure modes |
| `03_notes_and_audit/rrf_bug_explanation.md` | 4.4 KB | **FOUND** | Root cause analysis of Colab missing-file RRF bug |
| `03_notes_and_audit/ablation_notes.md` | 1.7 KB | **FOUND** | Feature group sensitivity findings and variance notes |
| `04_figures/architecture.pdf` | 46.4 KB | **FOUND** | End-to-end 7-stage method vector diagram (Left-to-Right) |
| `04_figures/workflow.pdf` | 41.1 KB | **FOUND** | Experimental training and evaluation lifecycle vector diagram |
| `04_figures/ablation_bar.pdf` | 28.6 KB | **FOUND** | Publication-ready ablation bar chart with error bars |
| `05_configs_and_env/a2_default.yaml` | 1.6 KB | **FOUND** | Assignment 2 default configuration |
| `05_configs_and_env/ablations.yaml` | 1.3 KB | **FOUND** | Feature group partition settings for ablations A1--A7 |
| `05_configs_and_env/base.yaml` | 0.8 KB | **FOUND** | Shared base configuration (domains, seeds, paths, candidate cutoffs) |
| `05_configs_and_env/proposed.yaml` | 1.4 KB | **FOUND** | Reranker hyperparameters and CV grid configuration |
| `05_configs_and_env/environment.txt` | 1.3 KB | **FOUND** | Complete environment freeze, OS, Python version, commit hash |
| `05_configs_and_env/requirements.txt` | 2.6 KB | **FOUND** | Python package requirements specification |
| `05_configs_and_env/run_all_a2.ps1` | 2.7 KB | **FOUND** | Windows PowerShell reproduction pipeline script |
| `05_configs_and_env/run_all_a2.sh` | 1.9 KB | **FOUND** | Linux/macOS Bash reproduction pipeline script |
| `06_logs/pytest_output.txt` | 2.1 KB | **FOUND** | Full test execution log (7/7 passed) |
| `06_logs/run_file_validation.txt` | 1.1 KB | **FOUND** | TREC run file validator output across all runs |
| `06_logs/determinism_check.txt` | 1.9 KB | **FOUND** | Seed 42 twin-execution comparison log |
| `06_logs/latex_warnings.txt` | 1.6 KB | **FOUND** | Grep scan for LaTeX build warnings and overfull boxes |
| `06_logs/pip_freeze.txt` | 14.8 KB | **FOUND** | Complete `pip freeze` environment capture |
| `06_logs/git_info.txt` | 0.4 KB | **FOUND** | Git commit hash, status, and execution timestamp |
| `06_logs/full_run_log.txt` | 3.1 KB | **FOUND** | Log of the full pipeline run |
| `06_logs/file_sizes.txt` | 24.6 KB | **FOUND** | Complete file size audit of `outputs/a2` |
| `07_code/src/a2/*.py` (17 files) | ~175 KB | **FOUND** | All Assignment 2 pipeline, evaluation, and plotting modules |
| `07_code/tests/*.py` (2 files) | 7.1 KB | **FOUND** | Unit test suite for evaluation harness and feature leakage |
| `08_run_files_sample/*.run` (8 files) | ~1.3 MB | **FOUND** | Validated TREC run files: proposed seeds 42--46, BM25, Dense, Classical |
| `09_report_source/main_a2.tex` | 2.4 KB | **FOUND** | Master Overleaf-format LaTeX source file |
| `09_report_source/sections_a2/*.tex` (16 files) | ~52 KB | **FOUND** | All 11 section texts and 5 script-generated table tex files |
| `09_report_source/refs.bib` | 2.7 KB | **FOUND** | BibTeX bibliography file |
| `09_report_source/make_architecture.py` | 11.8 KB | **FOUND** | Python source script generating vector architecture figures |
| `09_report_source/csv_to_latex.py` | 10.1 KB | **FOUND** | Python source script compiling CSVs to LaTeX booktabs tables |
| `09_report_source/main_a2.log` | 22.9 KB | **FOUND** | Complete LaTeX compilation log from Tectonic engine |

---

## 2. Missing Items and Failure Audit

- **Files Missing**: **NONE** (0 missing files; all requested tables, figures, code, and logs found and copied).
- **Commands That Errored**: **NONE** (all reproduction commands exited with code 0).
- **Tests That Failed**: **NONE** (7 of 7 unit tests passed cleanly).

---

## 3. Safety and Security Redaction Audit

- **Automated Secrets Scan**: Executed comprehensive regex scan across all text and code files in `review_package/` matching patterns for Hugging Face tokens (`hf_`), OpenAI keys (`sk-`), GitHub PATs (`ghp_`), AWS credentials (`AKIA`), and password strings.
- **Redactions Made**: **0 redactions needed** (no live credentials or secrets detected in repository files).

---

## 4. Verification Check Statuses

| Verification Check | Status | Evidence Log | Notes |
|---|---|---|---|
| **pytest Test Suite** | **PASS** | `06_logs/pytest_output.txt` | 7 passed in 2.6s (hand-computed nDCG@10, TREC I/O, leakage guard) |
| **TREC Run File Validation** | **PASS** | `06_logs/run_file_validation.txt` | All 43 run files validated clean (6 columns, strictly ranked 1--100) |
| **Numerical Determinism** | **PASS** | `06_logs/determinism_check.txt` | Seed 42 run twice: Run 1 = 0.18546, Run 2 = 0.18546, Diff = **0.00000** |
| **LaTeX Compilation & Warnings** | **PASS** | `06_logs/latex_warnings.txt` | `main_a2.pdf` compiled cleanly (18 pages); 0 undefined references/citations |
