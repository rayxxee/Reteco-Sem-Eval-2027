# RETECO SemEval-2027 Task 1 (Sub-track 1a) — Assignment 3 Manifest

## 1. Source Code & Pipelines (`src/a3/`, `configs/a3/`, `colab/`)
- `src/a3/bm25_sanity.py`, `src/a3/bm25_clean.py`: BM25 sanity audit, `eval_utils.py` bug fix verification, `BM25-Clean`, `RRF-Clean512`, and `Classical LGBM (BM25-Clean@50)`.
- `src/a3/first_stage_fusion.py`: First-stage pool diagnosis and 5-fold grouped Train-CV fusion/residual/small-N regularization.
- `src/a3/temporal_decomposition.py`: Regex + spaCy `en_core_web_sm` temporal query decomposition and 5 `tp_*` features.
- `src/a3/cross_encoder.py`: Local CPU `MiniLM-L-6-v2` + cached T4 `bge-reranker-base` evaluation and LambdaRank fusion.
- `src/a3/eval_finetuned_dense.py` + `colab/a3_finetune_bge.{py,ipynb}`: Train-only contrastive MNRL fine-tuning (Temporal Hard Negs vs Random Neg Control, 3 seeds).
- `src/a3/eval_13domains.py` + `colab/a3_scale_13domains.{py,ipynb}`: 6-domain scaling evaluation (69 dev queries, 215,878 docs).
- `src/a3/run_final_suite.py` + `configs/a3/final_*.yaml`: Frozen 5-seed final evaluation across 27 systems + checkpoint export.
- `src/a3/run_ablations.py`: 5-seed, 13-variant ablation study with domain-stratified 10k bootstrap CIs.
- `src/a3/stats.py`: 10,000 paired randomization tests, bootstrap CIs, 14-pair Holm-Bonferroni, MDE power analysis, Kendall's tau.
- `src/a3/error_analysis.py`: Pre-registered 8-rule error taxonomy, duplicate/shortcut/skew audits, qualitative case studies.
- `src/a3/build_comparisons.py`: Internal Pareto tradeoff table (`tradeoffs.csv`) and external comparison table (`external_comparison.csv`).
- `src/a3/generate_figures_and_tables.py`: 7 Okabe-Ito PDF/PNG figures, 6 booktabs `.tex` tables, 145 letters-only `numbers.tex` macros.
- `src/a3/package_submission.py`: Builds and verifies `RETECO_A3_submission.zip` and Overleaf-ready `report_a3_overleaf.zip`.

## 2. Authoritative Outputs (`outputs/a3/`)
- **Tables (`outputs/a3/tables/`):** `main_results_a3.csv`, `compute_cost.csv`, `proposed_a3_full_cv.csv`, `ablations_a3.csv`, `significance_a3.csv`, `metric_kendall_tau.csv`, `scale_6domains.csv`, `scale_6domains_per_domain.csv`, `error_categories.csv`, `tradeoffs.csv`, `external_comparison.csv`, `bm25_sanity_reruns.csv`, `candidate_recall_bm25_clean.csv`, `cross_encoder.csv`, `finetuned_dense.csv`, `first_stage_fusion.csv`, `temporal_decomposition.csv`.
- **Checkpoints (`outputs/a3/checkpoints/`):** `final_proposed_a3_seed{42..46}.txt`, `final_proposed_a3_meta.json`, `classical_bm25clean_seed{42..46}.txt`, `proposed_a3_seed{42..46}.txt`.
- **Runs & Logs:** `outputs/a3/runs/` (validated 6-column TREC runs), `outputs/a3/runs_6domains/` (30 scaled TREC runs), `outputs/a3/logs/` (JSON experiment logs), `outputs/a3/predictions/per_query_scores_a3.parquet`.
- **Diagnostic & Audit Notes:** `bm25_sanity.md`, `first_stage_diagnosis.md`, `temporal_coverage.md`, `scale_6domains.md`, `ablation_notes.md`, `stats_notes.md`, `error_taxonomy.md`, `error_analysis.md`, `comparison_notes.md`, `deviations.md`, `reviewer_audit.md`, `environment.txt`, `final_checklist_audit.md`.

## 3. Paper, Slides, Demo, Tests & Submission Archives
- **12-Section Paper:** `report/a3/main.tex`, `report/a3/main.pdf` (11 pages), `report/a3/numbers.tex`, `report/a3/sections/*.tex`, `report/a3/tables/*.tex`, `report/a3/figures/*.{pdf,png}`, `report/refs.bib`.
- **Presentation Slides:** `report/a3/slides/slides.tex`, `report/a3/slides/slides.pdf` (14 pages), `report/a3/slides/speaker_notes.md`.
- **Interactive Checkpoint Demo:** `demo/app.py`, `demo/build_demo_data.py`, `demo/data/dev_demo_bundle.json`, `demo/screenshots/*.png`, `demo/README.md`, `demo/demo_script.md`.
- **Automated Test Suite (`tests/`):** `test_a3_runs.py`, `test_eval_utils.py`, `test_features_a2.py`, `test_maxp.py`, `test_report_numbers.py`, `test_stats_notes.py` (20 tests).
- **Reproducibility Scripts:** `run_all_a3.ps1`, `run_all_a3.sh`, `requirements.txt`.
- **Submission Zips (gitignored):** `RETECO_A3_submission.zip`, `report_a3_overleaf.zip`.
