# Review Package v2 Manifest — SemEval 2027 Task 1 (Sub-track 1a)

This review package contains the complete, reproducible submission artifact suite for Assignment 2,
incorporating the Colab T4 GPU dense embeddings (Ablation A6: sequence length 512 & MaxP chunking),
updated LaTeX report, comprehensive ablation tables, significance tests, and verified execution logs.

## Real Log Verification Statuses

- **Unit & Regression Tests (pytest)**: `PASS (9/9 passed)`
- **TREC Run Format Validation**: `PASS (51 runs validated, 0 failures)`
- **Pipeline Determinism Check**: `PASS (100% bit-exact across seeds)`
- **Colab Embedding Integrity & Cosine Verification**: `PASS (60/60 checks, cosine=1.00000)`
- **Ablation A6 Pipeline Execution**: `PASS (A6a, A6b, A6c evaluated)`

## Directory Structure and Contents

```
review_package_v2/
├── 01_report/
│   └── main_a2.pdf                     # Compiled 19-page camera-ready report
├── 02_results_tables/
│   ├── main_results.csv                # Primary baseline vs proposed comparison
│   ├── candidate_recall.csv            # Candidate recall ceilings across splits
│   ├── ablations.csv                   # A1-A7 ablation summary (including A6a, A6b, A6c)
│   ├── significance.csv                # 13 hypothesis tests with Holm correction
│   ├── subgroups.csv                   # Query stratification performance metrics
│   ├── a6_results.csv                  # Sequence length 256 vs 512 per-domain evaluation
│   ├── a6_gold_length.csv              # Gold document length distribution & query split
│   └── ablation_per_query.csv          # Per-query dev metrics across all ablations
├── 03_notes_and_audit/
│   ├── audit_notes.md                  # BM25/TF-IDF discrepancy and data audit
│   ├── stats_notes.md                  # Plain-language statistical significance notes
│   ├── ablation_notes.md               # Empirical findings and subgroup commentary
│   └── preliminary_verification.md     # Pipeline verification report and sample runs
├── 04_figures/
│   ├── architecture.pdf                # Vector system architecture diagram
│   └── ablation_bar.pdf                # Bar chart with error bars (A1-A6)
├── 05_configs_and_env/
│   ├── base.yaml                       # Shared paths and domain configuration
│   ├── proposed.yaml                   # LambdaMART hyperparameters
│   ├── ablations.yaml                  # Ablation definitions and feature sets
│   └── requirements.txt                # Pinned dependency environment specification
├── 06_logs/
│   ├── pytest_final.txt                # Real execution log of test suite (9/9 passed)
│   ├── validate_runs_final.txt         # Real validation log of 51 TREC run files
│   ├── determinism_check.txt           # Determinism log (100% bit-exact across seeds)
│   ├── verify_colab.txt                # Colab embedding verification (60/60 checks PASS)
│   └── run_a6.txt                      # Execution log of A6 ablation suite
├── 07_code/
│   ├── a2/                             # Pipeline scripts (rerank, ablations, stats, etc.)
│   ├── data_utils.py                   # Data loaders for corpus and queries
│   ├── evaluate.py                     # TREC evaluation routines
│   └── features.py                     # Feature extraction functions
├── 08_run_files_sample/
│   ├── proposed_seed42.run             # Sample TREC run for full proposed system
│   ├── classical_seed42.run            # Sample TREC run for classical baseline
│   ├── a6b_seed42.run                  # Sample TREC run for A6b 512-token reranker
│   ├── a6_dense512_dev.run             # Frozen Dense 512 retrieval run
│   ├── a6_maxp_dev.run                 # MaxP chunked retrieval run
│   └── a6_dense256_dev.run             # Frozen Dense 256 retrieval run
├── 09_report_source/
│   ├── main_a2.tex                     # Master LaTeX report document
│   ├── refs.bib                        # Bibliography file
│   └── sections_a2/                    # Section tex source files and generated tables
├── colab/
│   ├── a6_encode_512.ipynb             # Google Colab T4 GPU encoding notebook
│   ├── README_colab.md                 # Reproduction guide and Colab execution details
│   └── embedding_file_listing.txt      # Inventory of Colab embedding files and sizes
├── CHANGES.md                          # Comprehensive issue resolution change log
└── MANIFEST.md                         # Package contents and validation report
```

## Summary of Core Empirical Findings

1. **Dense Semantic Primacy**: Dense representations constitute the foundation of ranking quality. Removing dense features (Ablation A2) drops performance from **0.18749** to **0.13178**.
2. **Lexical Bottlenecks**: Restricting candidates to BM25 top-50 (Ablation A5a) drops nDCG@10 to **0.05228**, proving that lexical candidate pools severely bottleneck neural and tree rerankers.
3. **Sequence Length Impact (A6)**: Encoding at 512 tokens improves frozen dense retrieval (+0.02886) and the full proposed system (+0.03297, reaching **0.22046 ± 0.01373**), but the 95% bootstrap confidence interval spans zero at this sample size (n=32 queries). Therefore, in adherence to strict scientific standards, we do not claim a statistically verified improvement.
4. **MaxP Degradation (A6c)**: MaxP chunked scoring degrades Macro nDCG@10 to **0.09989** (-0.14794 vs Dense256), indicating that uncontextualized chunk similarity introduces severe false-positive noise.
