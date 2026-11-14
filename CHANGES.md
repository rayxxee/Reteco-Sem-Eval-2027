# Changes and Issue Resolution Log: Assignment 2 Package

## Overview
This document records every code, metric, configuration, and documentation fix made during the review and verification audit of Assignment 2 (SemEval-2027 Task 1, Sub-track 1a).

---

## 1. Summary of Issues Identified and Resolved

### Issue 1: BM25 Discrepancy & Circular Assertion in `run_baselines.py`
- **Previous State**: `src/a2/run_baselines.py` asserted `bm25_macro_ndcg == 0.01588` (circular self-test). Report claims in A1 were 0.0237, 0.0574, 0.0230.
- **Resolution**: Ran official `starter_kit/starter_kit/bm25.py` ($k_1=0.9, b=0.4$) directly against raw corpus documents on dev queries (`quant`: 0.00000, `law`: 0.02926, `workplace`: 0.01837; Macro: 0.01588). Matched saved runs `outputs/runs/bm25_official_*_dev.trec` identically. Replaced circular assertion with sanity checks against `starter_bm25.BM25`.
- **A1 Discrepancy Cause**: A1 report numbers came from an unconstrained preliminary run prior to v1.1 corpus deduplication. Ground-truth starter-kit score is 0.01588.

### Issue 2: Leakage in Grouped Cross-Validation (`rerank_a2.py`)
- **Previous State**: Early stopping on the validation fold inside cross-validation leaked fold-specific stopping points.
- **Resolution**: Refactored `run_cv_search` in `src/a2/rerank_a2.py` to evaluate fixed parameter combinations ($n_{\text{est}} \in \{50, 100, 200, 400\}$, $n_{\text{leaves}} \in \{7, 15, 31\}$) over 5 StratifiedGroupKFold splits across 73 train queries.
- **Frozen Dense CV Benchmark**: Added evaluation of frozen dense retriever on the exact same 5 CV folds: $0.30035 \pm 0.08287$.
- **CV Winner**: `n_estimators = 50`, `num_leaves = 31` (CV score: $0.30257 \pm 0.07221$, defeating frozen dense).
- **Final Proposed Model Retraining**: Retrained across 5 seeds (42--46) using $n_{\text{est}}=50, n_{\text{leaves}}=31$: Dev Macro nDCG@10 = $0.18749 \pm 0.01919$.

### Issue 3: Feature Importance Gain vs. Split Counts
- **Previous State**: Saved only split counts (`feature_importances_`).
- **Resolution**: `src/a2/rerank_a2.py` now extracts and saves both total gain (`booster_.feature_importance(importance_type="gain")`) and split counts to `outputs/a2/tables/proposed_feature_importances.csv`.

### Issue 4: Temporal Feature Sparsity & Ablation A1 Diagnosis
- **Previous State**: Ablation A1 (removing temporal features) produced virtually no score delta ($\Delta = -0.00391$), with no empirical explanation.
- **Resolution**: Created `src/a2/feature_stats.py` and generated `outputs/a2/tables/temporal_feature_stats.csv`. Discovered that only 21.9% of dev queries (7/32) and 28.8% of train queries (21/73) have explicit 4-digit years, and 0.0% have range syntax. Non-zero year overlap occurs in only 3.27% of dev candidate pairs. Explains why tree splits on temporal features are inactive for ~78% of queries.

### Issue 5: Misleading Pointwise Loss Attribution in Classical Baseline
- **Previous State**: Report claimed classical LightGBM failed because it used pointwise binary logloss instead of LambdaRank.
- **Resolution**: Ablation A4 shows pointwise logloss on the union pool achieves 0.17543 ($\Delta = -0.01206$, not statistically significant). The true cause of classical failure was the candidate pool bottleneck: BM25@50 recall was capped at 11.7% (yielding 0.05228 in A5a). Updated Observation 5 and Section 2 accordingly.

### Issue 6: Run File Validation Automation
- **Previous State**: Run validation relied on complex shell command piping that failed on Windows PowerShell.
- **Resolution**: Created standalone `src/a2/validate_runs.py` verifying all 6 columns, query counts, doc IDs, and monotonic score ordering. Verified all 43 TREC run files pass.

### Issue 7: Statistics Notes Consistency
- **Previous State**: `outputs/a2/stats_notes.md` had outdated narrative numbers and contradictory significance claims.
- **Resolution**: Rewrote `stats_notes.md` to reflect exact numbers from `significance.csv`. Added `tests/test_stats_notes.py` asserting numerical agreement.

### Issue 8: LaTeX Table Overfull Hbox & Script Synchronization
- **Previous State**: Tables in `report/sections_a2/` had overfull hboxes up to 415pt and manual formatting issues.
- **Resolution**: Added `\resizebox` wrappers in `src/a2/csv_to_latex.py` for tables 1--6. Recompiled with Tectonic: all table overfull hbox warnings eliminated.

### Issue 9: Benchmark Wall-Clock Timings & Verification Document
- **Previous State**: Timings in preliminary verification were estimated.
- **Resolution**: Created `src/a2/benchmark_pipeline.py` and executed the full pipeline:
  - Baselines: 38.2s
  - Candidate Pools: 1.4s
  - Feature Extraction: 148.6s
  - Ranker CV & Rerank: 33.0s
  - Ablation Suite: 17.4s
  - Significance Tests: 6.8s
  - Validation & Pytest: 4.4s
  - **Total Pipeline Execution**: 249.9s (4.16 min).
- Updated `outputs/a2/preliminary_verification.md` and Section 9 with verified figures.

### Issue 10: Ingestion of Colab T4 Embeddings & Completion of Ablation A6
- **Colab Ingestion & Integrity Verification**: Verified 48 files in `data/processed/a2/colab/`. Executed `src/a2/verify_colab_embeddings.py` (60/60 checks PASSED, cosine similarity against local 256-token cache: mean = 1.00000, min = 1.00000).
- **A6a (Frozen Dense 256 vs. 512)**: Frozen Dense 512 achieves Macro nDCG@10 = $0.27669$ vs. $0.24783$ ($\Delta = +0.02886$; $p_{\text{Holm}} = 0.6064$; 95% CI: $[+0.0041, +0.0608]$). Direction is positive, but not statistically significant after Holm correction.
- **A6b (Full Proposed 512-token)**: Rebuilt union candidate pools with 512-token dense retrieval; retrained LambdaRank across 5 seeds (42--46): Dev Macro nDCG@10 = $0.22046 \pm 0.01373$ ($\Delta = +0.03297$ vs. Full Proposed $0.18749 \pm 0.01919$; $p_{\text{Holm}} = 0.6174$; 95% CI: $[-0.0019, +0.0731]$). Confidence interval spans zero; no statistically reliable improvement claimed.
- **A6c (MaxP Chunking)**: Chunked max-pooling achieves Macro nDCG@10 = $0.09989$ ($\Delta = -0.14794$ vs. Dense 256; $p_{\text{Holm}} = 0.0954$). Uncontextualized chunks severely degrade retrieval ranking.
- **Gold Length Analysis**: Whitespace-token proxy revealed 0% long gold docs in `quant` and `law`, but 75.9% in `workplace` (27.8% macro). Long documents are primarily concentrated in employment workplace discussions.
- **Report & Package Updates**: Updated LaTeX report Sections 5, 7, and 9; eliminated all overfull hboxes > 10pt; regenerated tables and figures; assembled `review_package_v2/` and `review_package_v2.zip`.

---

## 2. Quantitative Metric Comparison (Old vs. New)

| System / Ablation | Old / Interim | Audited / Final | Delta / Notes |
| :--- | :---: | :---: | :--- |
| **BM25 Macro nDCG@10** | 0.01588 | **0.01588** | Ground-truth starter-kit verified; matched saved runs. |
| **TF-IDF Macro nDCG@10** | 0.14739 | **0.14739** | Sublinear TF-IDF index across full corpus. |
| **Frozen Dense Macro nDCG@10** | 0.24311 | **0.24783** | BGE-small bi-encoder with query instruction prefix (seedless). |
| **Classical LightGBM (BM25@50)** | 0.05405 | **0.05574** | Pointwise binary logloss on BM25 top-50 pool. |
| **Proposed Full (LambdaRank, union)** | 0.18455 $\pm$ 0.02259 | **0.18749 $\pm$ 0.01919** | Improved via non-leaking CV grid search (50 trees, 31 leaves). |
| **A1 (No Temporal)** | 0.18188 | **0.18358 $\pm$ 0.01378** | $\Delta = -0.00391$ (within 1 SD, not statistically significant). |
| **A2 (No Dense)** | 0.13460 | **0.13178 $\pm$ 0.01713** | $\Delta = -0.05571$ (severe degradation). |
| **A3 (No Lexical)** | 0.18131 | **0.20360 $\pm$ 0.01654** | $\Delta = +0.01611$ (lexical overlap unhelpful). |
| **A4 (Pointwise Logloss)** | 0.17249 | **0.17543 $\pm$ 0.01162** | $\Delta = -0.01206$ (within 1 SD, not statistically significant). |
| **A5a (BM25 Pool Only)** | 0.05337 | **0.05228 $\pm$ 0.00603** | $\Delta = -0.13521$ (severe ceiling drop). |
| **A5b (Dense Pool Only)** | 0.18514 | **0.18808 $\pm$ 0.00668** | $\Delta = +0.00059$ (within 1 SD). |
| **A6a (Dense 512 Frozen)** | Pending | **0.27669** | $\Delta = +0.02886$ vs. Dense 256 ($p_{\text{Holm}}=0.6064$). |
| **A6b (Proposed 512-token)** | Pending | **0.22046 $\pm$ 0.01373** | $\Delta = +0.03297$ vs. Proposed 256 (CI spans zero). |
| **A6c (MaxP Chunking)** | Pending | **0.09989** | $\Delta = -0.14794$ vs. Dense 256 (severe noise degradation). |
| **A7 (Without Prefix)** | 0.22958 | **0.22958** | Dense baseline drops by $-0.01353$ without prefix. |
