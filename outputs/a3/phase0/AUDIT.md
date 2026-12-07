# Phase 0 Audit (A3)

Branch `a3`, created from `main` @ `87f8f96`. Audit date: 2026-12-07.
Scope: (a) the A1/A2 code, configs and outputs; (b) the **pre-existing A3 package already on `main`** (19 commits by a teammate, 2026-12-05). We audit (b) as prior work. We do not assume it is correct.
Every claim below cites a file. Reproduction results are in [`repro_check.csv`](repro_check.csv), summarised in §5.

---

## 1. Inventory

### 1.1 Code
| Area | Files | Role |
|---|---|---|
| A1 | `run_phase1.py` … `run_phase5_error_analysis.py`; `src/{bm25_retriever,dense_retriever,evaluate,features,reranker,data_utils}.py`; `notebooks/` (5) | A1 pipeline. `data_utils.py` is the shared data loader. |
| A2 | `src/a2/` (30 modules) | Pipeline (`run_all_a2.ps1`): `run_baselines` → `trivial_baselines` → `candidates` → `features_a2` → `rerank_a2` → `ablations` → `run_a6` → `stats` → report generators (`generate_report_numbers`, `csv_to_latex`, `make_architecture`). The `build_review_package_v*` modules are packaging only. `candidate_pool.py`, `feature_extractor.py`, `ltr_ranker.py`, `pipeline.py` and `benchmark_pipeline.py` are older, parallel implementations that the A2 run scripts do not call. |
| Existing A3 | `src/a3/` (16 modules) | `bm25_sanity`, `bm25_clean`, `experiment_logger`, `first_stage_fusion`, `temporal_decomposition`, `cross_encoder`, `eval_finetuned_dense`, `run_final_suite`, `run_ablations`, `stats`, `error_analysis`, `eval_13domains` (actually evaluates 6 domains), `build_comparisons`, `generate_figures_and_tables`, `package_submission`. |
| Phase 0 (new) | `src/a3/phase0_repro.py`, `src/a3/phase0_dataset_stats.py` | Reproduction driver and dataset statistics. They write only to `outputs/a3/phase0/`. |
| Colab | `colab/` (8) | A2: `a6_encode_512.ipynb`. A3: `a3_finetune_bge.*`, `a3_scale_13domains.*`, `run_bge_reranker_gpu.py`. |
| Tests | `tests/` (6 files, 20 tests) | eval utils, A2 features, MaxP, A3 runs, report numbers, stats notes. |
| Run scripts | `run_all.sh` (A1), `run_all_a2.{ps1,sh}`, `run_all_a3.{ps1,sh}` | The A2 scripts call `py -3.12`. That launcher is not installed on this machine. |

### 1.2 Configs
`configs/{base,proposed,ablations}.yaml` (A2). `configs/a2_default.yaml` is not used by the A2 pipeline: it says 150 trees / 15 leaves / depth 4, which matches no run. `configs/a3/*.yaml` (9) belong to the existing A3.

### 1.3 Outputs (tracked)
- **`outputs/a2/`**:
  - `checkpoints/`: 10 boosters, 5 classical + 5 proposed.
  - `runs/`: 10 dev runs, S3 and S5 × 5 seeds. **No A6 runs are saved.**
  - `tables/`: 17 CSVs.
  - `figures/`: 5 files.
  - Notes: `environment.txt`, `audit_notes.md`, `stats_notes.md`, `ablation_notes.md`.
- **`outputs/a3/`** (existing A3):
  - `tables/`: 17 CSVs.
  - `runs/`: 152; `runs_6domains/`: 30 plus a timing file; `logs/`: 131 JSON.
  - `checkpoints/`: 16; `predictions/`: 3 parquet.
  - `figures/`: 7 figures in PDF and PNG.
  - 13 notes files.
- **`report/`**:
  - A1 tex.
  - `report/sections_a2/` and `numbers.tex` (235 macros).
  - `report/a3/`: 12 sections, `numbers.tex` with 145 macros, `main.pdf` (11 pages), and slides in `slides/`.
- **Repository hygiene:**
  - About 50 MB of RETECO corpus data is committed in `test_hf_download/track1_tempo/quant/`. It is CC BY-SA, but the prompt says **do not redistribute the corpus**, and it bloats the repo.
  - Eight zip archives are committed (about 7.5 MB in total).
  - `review_package{,_v2,_v3}/` hold duplicate snapshots of A2.
  - Recommendation: remove the data, zips and review packages from the tracked tree in Phase 10. They stay in history, and any rewrite of history is your decision.

### 1.4 Data and caches: what is present locally
| Artifact | Expected path (code) | Status |
|---|---|---|
| Track 1 data, quant/law/workplace | `data/raw/track1_tempo/{dom}/` (`src/data_utils.py:111`, `configs/base.yaml:15`) | **Downloaded in Phase 0** from HF `DataScience-UIBK/RETECO-SemEval2027`, pinned to rev `c21e10ba` ("v1.1: deduplicate Track 1 corpora", 2026-09-24 22:17 UTC). Byte sizes match the Hub. Document counts are 25,040 / 36,110 / 43,584. Train/dev queries are 24/10, 24/11 and 25/11. |
| iota / cardano / monero (existing-A3 audit only) | same | Downloaded queries, qrels and `duplicate_map` only. No documents. Dev queries are 3 / 15 / 19, so 69 in total over 6 domains. |
| Starter kit | `starter_kit/starter_kit/` (`src/a2/run_baselines.py:22`) | **Cloned in Phase 0** from `github.com/DataScienceUIBK/RETECO` @ `069fd1bc`. `bm25.py` and `BASELINE_RESULTS.md` are byte-identical to the copy in `RETECO_Submission_Code.zip`. `scorer.py` and `ir_metrics.py` have changed upstream; see DEVIATIONS P0-9. |
| A1 runs: BM25 / TF-IDF / dense × train/dev | `outputs/runs/*.trec` (`src/a2/candidates.py:89`) | **Extracted in Phase 0** from `RETECO_Submission_Code.zip` (gitignored). |
| Candidate and feature parquets | `data/processed/a2/{candidates,features}_{train,dev}.parquet` | Absent. **Regenerated in Phase 0.** |
| Embeddings: 256-token | `data/processed/*_corpus_embeddings.npy` or `outputs/embeddings_cache/` | **Absent.** Not needed for Phase 0: the A2 dense features use the scores in the saved dense TREC runs (`features_a2.py:84–90, 164–249`). |
| Embeddings: 512 / MaxP | `data/processed/a2/colab/*.npy` (`src/a2/run_a6.py:31`) | **Absent.** A6 cannot be re-run, and its runs were never saved. A6 numbers can only be checked against `a6_results.csv`. |
| Existing-A3 intermediates | `data/processed/a3/**` (features, CE cache, Colab FT outputs) | **Absent.** The existing-A3 numbers can only be **re-scored from saved runs**, not regenerated. |

---

## 2. Which A2 numbers have a backing file

| A2 number (report) | Backing file | Status |
|---|---|---|
| BM25 0.01588, TF-IDF 0.14739, Dense 0.24311 (+ R@10/MAP/MRR) | `outputs/a2/tables/baselines_all.csv`, `main_results.csv` | Backed, and reproduced from the saved runs (§5). |
| S3 0.05405, S5 0.18749 ± 0.01919, per-domain values | `main_results.csv`; per-query values in `ablation_per_query.csv`; runs in `outputs/a2/runs/` | Backed (§5). |
| S5 "seed 42 = 0.18455" | `ablation_per_query.csv` gives seed 42 = **0.17219**. 0.18455 is the 5-seed mean of an *earlier, superseded* model (`CHANGES.md:77`). | **Misattributed** (DEVIATIONS P0-15). |
| Table 3 recall ceilings | `candidate_recall.csv` | Backed (§5). |
| Ablations A1–A5b, A6b | `ablations.csv`, `ablation_per_query.csv` | Backed. Per-query values for 5 seeds exist. |
| A6a / A6c / A7 | `a6_results.csv`, `ablations.csv` | Aggregates only. **No run files and no embeddings**, so they cannot be re-scored. |
| 14 significance tests | `significance.csv`, `stats_notes.md` | Backed. Note that `mean_A` is the **query-mean** (0.19164 for Full), not the macro value (0.18749). |
| CV grid (50/31 winner 0.30257; dense 0.30035) | `cv_results_proposed.csv` | Backed. **But the value is biased by pool-only qrels** (DEVIATIONS P0-10). |
| Year coverage (21.5% dev, 28.4% train; 3.27%/3.55% of pairs) | `temporal_feature_stats.csv` | Backed. Recomputed independently in `dataset_stats.json`. |
| Workplace gold > 256 subwords, 23/29 = 79.3% | `a6_gold_length.csv` | Backed. |
| "Jaccard 0.040–0.052 (alphanumeric)" (`report/sections_a2/02_method_justification.tex:20`) | none | **Unbacked.** Replaced by `dataset_stats.csv`. |
| "BM25 0.0347" (A1 §8, §10) | not a repository run: the mean of the official Lucene numbers in `starter_kit/BASELINE_RESULTS.md`, hard-coded in `run_phase1.py:130–144` | **Not our run** (DEVIATIONS P0-4). |
| "Full Proposed (0.185)" (A2 Fig. 3 legend) | the seed-42 value 0.18455. The string is not in the current repository; the figure came from an earlier version | Stale (P0-2). |
| "200 trees" (A2 Figs 1–2) | `src/a2/make_architecture.py:221,288` (hard-coded) | **Wrong.** The boosters have 50 trees (P0-1). |

---

## 3. Audit of the pre-existing A3 package

### 3.1 What it is
- It is a different A3 design from the one in `A3_CLAUDE_CODE_PROMPT.md`:
  - BM25-Clean (D1);
  - a Dense-512@100 pool with interpolation, residual and regularised LambdaRank (D2);
  - MiniLM and bge-reranker cross-encoders (D3);
  - contrastive fine-tuning of BGE on Colab;
  - a 6-domain scaling study (D4).
- Its headline system is "Proposed-A3 Full" (37 features, 5 groups, including MiniLM cross-encoder features), at 0.3105 ± 0.0068 dev and CV 0.38826.
- Its paper has 12 sections, but **they do not follow the brief's mandated §6 structure**: there are extra "Diagnostics & Deviations" and "Statistical & Scaling" sections, Limitations and Conclusion are merged, and "Comparison with Relevant Work" is not its own section.

### 3.2 Findings
| # | Finding | Evidence | Severity |
|---|---|---|---|
| X1 | **Train-CV uses pool-only qrels.** `build_train_qrels` builds train qrels from the labels of the candidate pool, so gold documents outside the pool do not count, and queries with no gold in the pool are dropped. This inflates every CV number (0.38826 vs dev 0.3105). It also **biases pool selection**: a lower-recall pool is not penalised for the gold documents it misses. The same defect is in A2 (`rerank_a2.py:149–154`, P0-10). | `src/a3/first_stage_fusion.py:227–244`, `run_final_suite.py` (same `train_qrels`) | **High** (selection validity) |
| X2 | **Early stopping on the held-out CV fold.** `eval_set` is the validation fold. `best_iteration_` is then averaged into `resolved_n_estimators` (Full: 18 trees). The CV score is therefore optimistic, because the fold both selects and scores. | `first_stage_fusion.py:336–349`; `run_final_suite.py:149–157` | Medium |
| X3 | **Design decisions were possibly dev-informed.** Hyperparameters are selected by CV. But the *feature-group* composition of "Full" (MiniLM CE rather than bge CE, temporal-parse features) is fixed in `configs/a3/final_proposed_a3.yaml` after a sequence of experiments whose dev scores were all computed and logged first. The code cannot show which choices those dev scores influenced. Treat as "possibly dev-informed". | `outputs/a3/logs/*` timestamps; `run_final_suite.py:335` | Medium |
| X4 | **Two different systems are called "Proposed-A3".** D2 says the CV-selected Proposed-A3 is `3b_dense512_interp_a` (α = 0.3, dev 0.2491). The headline "Proposed-A3 Full" (0.3105) is a later system with a separate CV. | `outputs/a3/deviations.md` D2; `main_results_a3.csv` | Medium (clarity) |
| X5 | The cross-encoder depth is reported for k ∈ {20, 30, 50} on dev, and the text features **k = 20**, which is the dev-best MiniLM value. No train-CV choice of k was found. | `main_results_a3.csv`; `cross_encoder.py` | Medium (dev selection) |
| X6 | **Fine-tuning hardware cannot be verified.** README and `compute_cost.csv` say "Colab A100". D4 says A100/L4 allocation *timed out*, and `colab/README_a3_finetune.md` says T4. The local logs record train time = 0 and `git_dirty: true`. No Colab-side log is in the repository. | `README.md:203`; `outputs/a3/deviations.md` D4; `outputs/a3/logs/ft_bge_*` | Low–Medium |
| X7 | Files named `*13domains*` evaluate 6 domains. | `src/a3/eval_13domains.py`, `colab/a3_scale_13domains.*` | Low |
| X8 | **Hand-typed result numbers.** About 20 numeric literals in sections 03, 04, 07, 08, 09, 10 and 11 (e.g. "SD = 0.1719", "+0.0925", "0.6141 vs 0.2967", "MDE ~0.09"), plus about 22 in `slides.tex`. The slides also say "31 leaves, 100 trees" (`slides.tex:66`), which is wrong for every model. | `grep` of `report/a3/**/*.tex` | Medium |
| X9 | D1 changed the **A2** evaluator in place (`src/a2/eval_utils.py`). The fix is correct: under the old code, any document with score exactly 0.0 was moved *above* every positively scored document. But it modifies A2 code. Phase 0 scores every run with both versions to show whether any A2 number depended on the bug (§5). | `git show 1bf52a3 -- src/a2/eval_utils.py` | Info (verify) |
| X10 | Seed SD uses `np.std` with ddof = 0 (population SD) in both A2 and A3. With 5 seeds the sample SD is √(5/4) ≈ 1.118× larger. This must be stated or changed. | `rerank_a2.py:452`; the A3 tables | Low |

### 3.3 Leakage checks (code reading)
- **A2 `rerank_a2.run_proposed_cv`** receives `dev_qrels_by_domain` but **never uses it**. Folds are `StratifiedGroupKFold(5, shuffle, rs = 42)` over train query IDs only. **No dev leakage**, but see X1 / P0-10.
- **Existing A3:** CV selection uses train queries only (X1 and X2 still apply). There is no code path that fits on dev labels. Dev-informed *design* decisions (X3, X5) are process-level and cannot be ruled out from the code.
- An automated leakage test (dev query IDs ∉ any training frame, fold or fitted statistic) is a Phase 1 deliverable.

---

## 4. Environment
- See `env/requirements-lock.txt` and `env/system_info.txt`.
- The virtual environment is Python 3.13.5 (A2 used 3.12.10), with the A2-pinned versions of lightgbm (4.6.0), pytrec_eval-terrier (0.5.10), scikit-learn (1.8.0), pandas (2.3.3) and numpy (2.4.4).
- torch and sentence-transformers are **not yet installed**. They are not needed for Phase 0, and the connection to PyPI was about 33 KB/s.

## 5. Reproduction summary
Source: [`repro_check.csv`](repro_check.csv) (256 rows; 251 have a claim to compare against). Produced by `python -m src.a3.phase0_repro --rerun-bm25` in about 3 minutes. Log: `logs/repro.log`.

**Result: 251/251 checks pass; maximum |Δ| = 1e-5 (5-decimal rounding).**

| What | Claimed | Reproduced | How |
|---|---|---|---|
| BM25 macro nDCG@10 | 0.01588 | 0.01588 | Saved A1 run, **and** a from-scratch re-run of `starter_kit/bm25.py`. The top-100 lists are identical for 32/32 queries. |
| TF-IDF | 0.14739 | 0.14739 | Saved A1 run |
| Dense-256 | 0.24311 | 0.24311 | Saved A1 run |
| S3 (5 seeds) | 0.05405 ± 0 | 0.05405 ± 0 | Re-predicted from the boosters on regenerated features. Top-100 identical to the saved A2 runs for 32/32 queries, every seed. |
| S5 (5 seeds) | 0.18749 ± 0.01919 | 0.18749 ± 0.01919 (ddof 0); **0.02146 with ddof 1** | Same procedure. Per-query nDCG@10 matches `ablation_per_query.csv` exactly (max \|Δ\| = 0) for all seeds. |
| S5 per seed 42…46 | (`ablation_per_query.csv`) | 0.17220 / 0.18956 / 0.17487 / 0.22397 / 0.17685 | **Seed 42 is 0.17220, not 0.18455** (DEVIATIONS P0-15). |
| All 4 metrics × 3 domains × macro, for every system above | `baselines_all.csv`, `main_results.csv` | all pass | |
| Recall ceilings (Table 3): 8 rows × {BM25@50, Dense@100, Union, pool size} | `candidate_recall.csv` | identical | `python -m src.a2.candidates` rewrote the tracked CSV **byte-identically** (`git status` clean) |
| Feature matrices | 13,882 train pairs (141 positives); 6,150 dev pairs | identical counts | `python -m src.a2.features_a2` (7 min) |
| A2 CV, dense on the same folds | 0.30035 | 0.30035 | Exact. **With full train qrels: 0.22773** (P0-10). |
| A2 CV, S5 50×31 (retrained) | 0.30257 | 0.30257 | Exact. **With full train qrels: 0.22137, i.e. below dense** (P0-10). |
| Legacy (pre-D1) evaluator vs current | – | **identical on every row** | D1 changed no A2 number. |
| Existing A3: 13 three-domain systems (re-scored from saved runs) | `main_results_a3.csv` | all match at 4 dp | Includes Proposed-A3 Full 0.3105, Dense-512 0.2711, CE MiniLM@20 0.3032, FT-BGE 0.3059. |
| Existing A3: 5 six-domain systems | `scale_6domains.csv` | all match at 4 dp | Uses the iota / cardano / monero qrels downloaded in Phase 0. |

**What could *not* be reproduced locally:**
- A6a / A6c / A7: no runs and no 512 or MaxP embeddings exist.
- Any existing-A3 *training* step: the `data/processed/a3` features, cross-encoder caches and Colab fine-tuning outputs are absent.

Those numbers are only "consistent with their saved runs", not regenerated.

**Tests:** `pytest tests` gives 19 passed and 1 failed. The failure is `test_maxp.py`, which needs the absent Colab MaxP embeddings; it should skip, not fail (fix in Phase 1). The existing-A3 `final_checklist_audit.md` claims 20/20, which only holds on the machine that has those embeddings.

**Operational issue found:** `rerank_a2.py --resume` **fails on this Windows checkout**. With `core.autocrlf=true`, the LightGBM text checkpoints are checked out with CRLF line endings, and LightGBM 4.6 refuses to parse them. The driver loads them with LF in memory (P0-14). Proposed fix for Phase 1: a `.gitattributes` entry `outputs/**/checkpoints/*.txt -text`.
