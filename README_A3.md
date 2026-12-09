# Assignment 3: Pretrained Relevance Signals Beat Feature-Based Reranking Under Data Scarcity

RETECO (SemEval-2027 Task 1), sub-track 1a: temporal retrieval, whole-query ranking. Branch `a3`.

**Authors:** Eiman Zahra, Muhammad Rayyan, Sadia Ahmad, Ahsan Haieder Zaidi
SEECS, National University of Sciences and Technology (NUST), Islamabad, Pakistan. Course instructor: Dr. Mehwish Fatima.

## Status

- **Final system, Proposed (final):** `0.3 · minmax_q(Dense-256) + 0.7 · minmax_q(MiniLM cross-encoder logit)`, applied to the BM25@100 ∪ Dense@100 candidate pool.
  - It was selected on corrected train cross-validation (CV) only, and the selection was frozen at commit `b7e9f0c`.
  - The evaluation protocol was pre-registered at `494e26d`.
  - Dev was evaluated exactly once, at `5c9c0b1`.
- **Dev results** (32 queries, macro nDCG@10):

  | System | Dev nDCG@10 |
  |---|---|
  | Proposed (final) | 0.3041 |
  | Dense-256 | 0.2431 |
  | S5 (the A2 LambdaRank) | 0.1875 |
  | A3-v0 system, from our earlier exploratory A3 iteration | 0.3105 |

  - Proposed (final) vs Dense-256: +0.061, 95% CI [+0.019, +0.111], p_Holm = 0.013.
  - The A3-v0 system's selection was possibly informed by dev results, and its runs cannot be regenerated locally.
- **Test set:** the official RETECO test set (13 domains) is released during the evaluation phase, **10–31 January 2027**.
  - All results here are on the dev split. No test results exist yet.
  - The frozen system will be submitted in that window.
- **Deliverables:**

  | Deliverable | Location | Notes |
  |---|---|---|
  | Paper | `paper/overleaf_upload.zip` | See `paper/README_OVERLEAF.md` |
  | Slides | `slides/overleaf_upload.zip` | |
  | Demo | `demo/a3h/` | |
  | Outputs | `outputs/a3/hybrid/`, `outputs/a3/dev/`, `outputs/a3/selection/` | |
  | Progress log | `outputs/a3/PROGRESS.md` | |

## Setup

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r env\requirements-lock.txt
```

The local pipeline is CPU-only:
- It was tested with Python 3.13.5 and LightGBM 4.6.0. `env/system_info.txt` lists the hardware.
- torch is not needed locally. The cross-encoder scores are computed on a Colab T4 (see step 3 below).

## Data

| Source | Pin | Notes |
|---|---|---|
| Data: Hugging Face `DataScience-UIBK/RETECO-SemEval2027` | revision `c21e10ba` (v1.1, deduplicated) | Track 1 only, placed in `data/raw/` |
| Starter kit: `github.com/DataScienceUIBK/RETECO` | commit `069fd1bc` | placed in `starter_kit/` |

Download the data with:

```powershell
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('DataScience-UIBK/RETECO-SemEval2027', repo_type='dataset', revision='c21e10ba8aa60eaa201f60fc4604364469c5ec17', local_dir='data/raw', ignore_patterns=['track2_recor/*'])"
```

Notes on what is and is not in the repository:
- **Corpus:** the corpus and the dense embeddings are not in the repository (licence and size).
- **Licence:** query and document texts come from Stack Exchange via TEMPO/RETECO and are under CC BY-SA 4.0. The code in this repository is for coursework.

## Execution order

`run_all_a3h.ps1` (Windows) and `run_all_a3h.sh` (bash) run the steps below in order:
- A step is skipped when its outputs already exist. Use `--force` (`-Force` in PowerShell) to re-run it.
- The scripts stop at step 3 if the cross-encoder scores are missing.

| # | Step | Command | Main outputs |
|---|---|---|---|
| 1 | A2 candidate pools and features (BM25@100 ∪ Dense@100, 27 features) | `run_all_a2.ps1` steps 1–3 | `data/processed/a2/features_{train,dev}.parquet` |
| 2 | Cross-encoder inputs (no labels) | `python -m src.a3.ce_inputs build` | `data/processed/a3h/ce/ce_inputs.zip` |
| 3 | **Colab pause:** score the pairs on a T4 GPU | see `colab/README_a3h_ce.md` | `data/processed/a3h/ce/ce_scores.parquet` |
| 3b | Check the returned scores | `python -m src.a3.ce_inputs verify` | content hash `655d4af2c598…` |
| 4 | Corrected CV of references and C1–C5 | `python -m src.a3.experiments --config configs/a3/hybrid/<exp>.yaml` for `cv_ref_*`, `cv_a2_grid`, `cv_c1_c3`, `cv_c2`, `cv_c4`, `cv_c5` | `outputs/a3/cv/` |
| 5 | Selection, frozen (do not re-freeze) | `python -m src.a3.selection`, then `python -m src.a3.selection_addendum` | `outputs/a3/selection/` |
| 6 | Nested CV | `python -m src.a3.nested_cv` | `outputs/a3/selection/nested_cv.csv` |
| 7 | The single dev evaluation | `python -m src.a3.dev_eval` | `outputs/a3/dev/` (runs, `per_query.csv`) |
| 8 | Results and statistics | `python -m src.a3.results_a3h` | `outputs/a3/hybrid/results/` |
| 9 | Ablations and their interpretation | `python -m src.a3.ablations_a3h`, then `python -m src.a3.ablation_interp_a3h` | `outputs/a3/ablations/`, `outputs/a3/hybrid/results/` |
| 10 | Error analysis, manual-label summary, same-thread census | `python -m src.a3.error_analysis_a3h`, `python -m src.a3.manual_labels_a3h`, `python -m src.a3.thread_docs_a3h` | `outputs/a3/hybrid/errors/` |
| 11 | Comparison and efficiency | `python -m src.a3.comparison_a3h`, `python -m src.a3.efficiency_a3h` | `outputs/a3/hybrid/results/` |
| 12 | Figures, macros, tables, Overleaf zips | `python -m src.a3.make_figures_a3h`, `python -m src.a3.make_overleaf_zip` | `outputs/a3/hybrid/figures/`, `paper/`, `slides/` |
| 13 | Checks | `python -m src.a3.consistency_check`, `python -m src.a3.predict_final --check-dev`, `python -m pytest tests` | console |

Notes on the steps:
- **Step 5:** the selection is frozen. `python -m src.a3.selection --freeze` must not be run again.
- **Step 7:** dev is evaluated exactly once. Re-running step 7 is deterministic and reproduces the committed runs. It is not a new evaluation.

### Regenerating the paper numbers
- Every number in the paper and slides is a macro in `paper/results_macros.tex` or a table in `paper/tables/`. All of them are generated from the output files by `python -m src.a3.make_tables_a3h`.
- `python -m src.a3.make_overleaf_zip` does the following:
  - regenerates the macros and tables;
  - copies the figures into `paper/figures/`;
  - rebuilds both Overleaf zips.
- `python -m src.a3.consistency_check` fails if any of the following holds:
  - a macro is stale, undefined or hard-coded;
  - a reference is unresolved;
  - an author name differs between documents;
  - the test-set note is missing.

### Running the frozen system on a new pool
`python -m src.a3.predict_final --pool <pool.parquet> --out <run.trec>`
- **Input:** a pool file with the columns `query_id`, `doc_id`, `dense_score` and `ce_minilm`.
- **Output:** a validated six-column TREC run.
- **Configuration:** alpha and the cross-encoder are read from the frozen `selection.json`.
- **Check:** `--check-dev` rebuilds the committed dev run from the cached scores.

## Demo

```powershell
.venv\Scripts\python.exe -m pip install -r demo\a3h\requirements.txt
.venv\Scripts\python.exe -m streamlit run demo\a3h\app.py
```

- The demo runs in scripted mode (saved runs and cached cross-encoder scores), so no model is loaded.
- `demo/a3h/DEMO_SCRIPT.md` is the 3.5-minute walkthrough.
- Fallback screenshots are in `demo/a3h/screenshots/`.

## Where things are

| What | Path |
|---|---|
| Protocol (pre-registered) | `outputs/a3/PROTOCOL_A3.md` |
| Deviations log | `outputs/a3/phase0/DEVIATIONS.md` |
| Selection report | `outputs/a3/selection/selection_report.md` |
| Dev runs (TREC) and per-query metrics | `outputs/a3/dev/runs/`, `outputs/a3/dev/per_query.csv` |
| Result tables (CSV) | `outputs/a3/hybrid/results/` |
| Error analysis | `outputs/a3/hybrid/error_analysis_a3h.md`, `outputs/a3/hybrid/errors/` |
| Figures | `outputs/a3/hybrid/figures/` |
| Progress log, final checklist, self-review | `outputs/a3/PROGRESS.md`, `outputs/a3/FINAL_CHECKLIST.md`, `outputs/a3/SELF_REVIEW.md` |
| Checksums of generated files | `MANIFEST.sha256` (check with `python -m src.a3.make_manifest --check`) |

## Frozen artefacts (SHA-256)

| File | SHA-256 |
|---|---|
| `outputs/a3/selection/selection.json` | `6438d094bd434bcebfd03f78b0294b6352df77f9b72ab5d489dd3a5b13b3f5b2` |
| `outputs/a3/PROTOCOL_A3.md` | `1e8e17013fdc84848bc0fe429db263107908ec3579afa2c3cc955baeb99dc346` |
| `outputs/a3/dev/runs/proposed_final.trec` | `9441ec18457798d939063fc55bfb3eb76a2665960c19b06e94d23ed0e9be682a` |
| Cross-encoder input and score content | `655d4af2c598113bd058dbc60eb272d95218740949bc2745846f991a8a374761` |

`MANIFEST.sha256` covers every generated file in `outputs/a3/hybrid/`, `paper/`, `slides/` and `demo/a3h/data/`.
