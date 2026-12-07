# A3 Progress Log

## Phase 0: Audit and exact reproduction (completed 2026-12-08, branch `a3`)

**Done**
- Environment:
  - `.venv` on Python 3.13.5, with A2-pinned packages; every pin had a cp313 wheel.
  - Lock file: `env/requirements-lock.txt`. Hardware: `env/system_info.txt`.
  - torch and sentence-transformers are not installed yet; they were not needed.
- Data:
  - RETECO Track 1 **v1.1**, pinned to HF rev `c21e10ba`; quant/law/workplace in full.
  - iota/cardano/monero: queries and qrels only, for the existing-A3 6-domain audit.
  - Starter kit cloned at `069fd1bc`.
  - A1 runs extracted from `RETECO_Submission_Code.zip`.
  - Everything verified: byte sizes, document counts and query counts.
- Rebuilt with the A2 modules, unchanged: candidate pools (byte-identical `candidate_recall.csv`) and features (13,882 / 6,150 pairs).
- `src/a3/phase0_repro.py`: **251/251 claimed numbers reproduce** (maximum |Δ| = 1e-5).
  - Covers BM25 (including a from-scratch starter-kit re-run), TF-IDF, Dense-256, S3, S5 (5 seeds, all 4 metrics, per domain, per query), the recall ceilings and the A2 CV.
  - Also covers 18 existing-A3 systems, re-scored from their saved runs.
  - Re-predicted rankings are byte-identical to the saved A2 runs. The pre-D1 and current evaluators agree on every number.
- `src/a3/phase0_dataset_stats.py`: one-tokenizer dataset statistics.
- Audit and deviation documents:
  - `outputs/a3/phase0/AUDIT.md`: inventory, number backing, existing-A3 audit X1–X10.
  - `outputs/a3/phase0/DEVIATIONS.md`: P0-1 … P0-19.

**Key numbers**
- S5 = 0.18749 ± 0.01919 (ddof 0) = **± 0.02146 (ddof 1)**. Seeds 42–46: 0.17220 / 0.18956 / 0.17487 / 0.22397 / 0.17685.
- Train-CV with **correct (full) qrels**: dense **0.2261** vs S5 **0.2185**. A2 reported 0.3003 vs 0.3026 using pool-only qrels, so the sign of the comparison reverses.
  - This uses the canonical convention: domain-macro per fold, then the mean over folds (DEVIATIONS P0-21).
  - The earlier values 0.2277 / 0.2214 were a query-mean diagnostic (`outputs/a3/phase0/cv_qrels_diagnostic.json`). They are superseded.
- 12/73 train queries (16%) have no gold document in the union pool.

**Surprises**
1. A2 train-CV used pool-only qrels (P0-10, P0-18). The existing A3 CV has the same flaw (AUDIT X1) and also early-stops on the held-out fold (X2).
2. "Seed 42 = 0.18455" belongs to a superseded model (P0-15).
3. The longest document is about 250k tokens, not 3k (P0-16).
4. The A2 boosters can't be loaded on a Windows CRLF checkout (P0-14).
5. A full A3 package by a teammate already exists on `main`. It is internally reproducible from its saved runs. Its weaknesses are the CV qrels, possibly dev-informed design choices, two systems both called "Proposed-A3", hand-typed numbers, and a section structure that doesn't follow the brief.

**Open questions for you**
1. Build on the existing A3 package or restart from the prompt's design (my recommendation is in the Phase 0 report).
2. Prompt §6 questions:
   - which Overleaf project (A1 `6acfc227…` or A2 `6af9dbc1…`), and whether it has git access;
   - page limit;
   - deadline, and whether Colab is available;
   - Beamer or PowerPoint, and the speaker split;
   - whether there is a test-phase submission.

## Phase 1: Infrastructure (hybrid plan §5.1; checkpoint 1, 2026-12-08)

**Done**
- New modules, with no clash with the prior-team `src/a3/*` files:
  - `src/a3/core.py`: constants, `config_hash`, CRLF-safe `load_booster`, `seed_stats` (ddof=1), `fold_stats` (SD and SE), reproducible `lgb_params`.
  - `src/a3/metrics.py`: per-query evaluation over every qrels query, `macro` / `query_mean`, a strict TREC writer and validator.
  - **`src/a3/cv_corrected.py`:**
    - frozen folds;
    - full-qrels fold scoring;
    - leakage guards (`assert_train_only`, `assert_fit_scope`, `inner_split`);
    - reference runs with provenance labels;
    - `LambdaRankSystem` (with an optional `init_score`, for C2);
    - `cv_pool_system`, `grid_cv`.
  - `src/a3/run_registry.py`: run ID, config hash, git commit and dirty flag, timestamps, runtime, peak RAM, versions, `index.csv`, idempotent.
  - `src/a3/cache.py`: content-addressed parquet cache.
  - `src/a3/experiments.py`: single entry point. Kind `cv_reference` only; the other kinds are added at their checkpoints.
- Frozen folds: `data/splits/train_cv_folds.csv` (= A2 folds) and the qid lists.
- Repo fixes:
  - `.gitattributes` (boosters load natively; P0-14);
  - `.gitignore` now admits `data/splits/` (the corpus stays ignored);
  - `test_maxp` skips when its embeddings are absent.
- Tests: 26 new tests in `tests/test_a3h_{metrics,trec,cv,leakage,determinism}.py`. **`pytest tests`: 46 passed, 1 skipped.**
- Smoke run: `python -m src.a3.experiments --config configs/a3/hybrid/smoke_cv_dense256.yaml` gives Dense-256 corrected CV = **0.22609** (sample SD 0.07283, SE 0.03257), equal to the Phase 0 anchor. The registry entry is in `outputs/a3/registry/`. A second invocation is skipped.

**Note on conventions** (DEVIATIONS P0-21): canonical corrected CV is domain-macro per fold: dense 0.22609 vs S5 0.21848. The hybrid plan's 0.2277 / 0.2214 were a query-mean diagnostic and are superseded; numbers in the paper and slides come only from `results_macros.tex`.

**Next: checkpoint 2.** Corrected CV of the references (Dense-256, BM25, TF-IDF, Dense-512 and BM25-Clean from the prior team) and C1–C3 grids, plus the old-vs-corrected A2 grid table. No torch needed.
## Checkpoint 2: corrected CV of references + C1–C3 (2026-12-08)
Train only (no dev data read). Report: `outputs/a3/cv/CV_REPORT.md`. Tables: `outputs/a3/cv/*.csv`. Registry entries: `outputs/a3/registry/cv_*`.

**Corrected train-CV nDCG@10** (domain-macro per fold; mean, SE over 5 folds; grid seed 42):

| System | CV | SE |
|---|---|---|
| C3 best | 0.2461 | 0.0292 |
| C2 best | 0.2382 | 0.0216 |
| Dense-256 | 0.2261 | 0.0326 |
| C1 best | 0.2252 | 0.0381 |
| Dense-512 (prior team) | 0.2087 | |
| BM25-Clean (prior team) | 0.1758 | |
| TF-IDF | 0.1569 | |
| BM25 | 0.0337 | |

- **Seed-averaged over seeds 42–46** (each candidate's best config, same folds):
  - C3 0.2295 ± 0.0162
  - C2 0.2238 ± 0.0155
  - C1 0.2049 ± 0.0141 (sample SD over 5 seeds)
  - The seed-42 grid maxima are optimistic (winner's curse).
- **A2 grid, old vs corrected:**
  - old scoring reproduces A2's `cv_results_proposed.csv` to 1e-16;
  - **3/12 configs beat dense under the old scoring, 0/12 corrected**;
  - the corrected best A2 config is 50×15 (old best: 50×31).
- **Tie-rule preview:** all three candidates are within 1 SE of the best (the SE is about 0.03), so the rule as written selects C1, which is below dense when seed-averaged. This must be decided before the selection is frozen (checkpoint 4).

## Checkpoint 3: torch gate and selection rule (2026-12-08; decided by the user)
- **Torch gate: Colab** (DEVIATIONS CP2-2). No local torch.
  - `src/a3/ce_inputs.py` built `data/processed/a3h/ce/ce_inputs.zip`: 6.5 MB, 20,032 union-pool pairs for train and dev, no labels. Content hash `655d4af2…`, committed in `outputs/a3/ce/ce_inputs_manifest.json`.
  - Notebook: `colab/a3h_ce_scoring.ipynb`, scoring with MiniLM and bge-reranker-base on a T4. Instructions: `colab/README_a3h_ce.md`.
  - **Waiting for the user to run it** and copy `ce_scores.zip` back.
- **Selection rule refined** before any cross-encoder score or dev evaluation (DEVIATIONS CP2-1). It uses the seed-averaged CV leader, then paired domain-stratified bootstrap CIs against simpler candidates. C1 = 50×15. Dense-256 is reported. Implemented in `src/a3/selection.py`.
- C4/C5 code and configs are ready (`candidates.py`, `configs/a3/hybrid/cv_c{4,5}.yaml`), tested with synthetic scores. **`pytest tests`: 53 passed, 1 skipped.**
- **Draft selection on C1–C3 only (not frozen):**
  - C3 0.2295, C2 0.2238, C1 0.2126, seed-averaged; Dense-256 is 0.2261.
  - The leader C3 clearly beats C1 (Δ +0.0175, 95% CI [+0.0013, +0.0349]), so the draft selects C3.
  - C3 vs Dense-256: Δ +0.0028, CI [−0.0330, +0.0351], which is indistinguishable.
  - Report: `outputs/a3/selection/selection_report.md`.

**Next:** when the scores are back, run `verify` → `cv_c4` → `cv_c5` → the draft selection with C1–C5. Then **checkpoint 4**: show `selection_report.md`, freeze, and write `PROTOCOL_A3.md` before any dev run.

## Checkpoint 4 (in progress): C4/C5 CV and draft selection with all candidates (2026-12-08)
- **Cross-encoder scores verified** (`python -m src.a3.ce_inputs verify`):
  - 20,032 rows; no NaNs; no duplicate keys; content hash `655d4af2…` matches.
  - Tesla T4 run. Model commits: MiniLM `233902d2…`, BGE `2cfc18c9…`.
  - Determinism re-score: maximum |Δ| 1.4e-6 (MiniLM) and 1.5e-5 (BGE).
  - T4 latency: 7.1 ms/pair (MiniLM) and 32.0 ms/pair (BGE).
  - Metadata and the score-file sha256 are in `outputs/a3/ce/`.
- **C5 corrected CV:** best is MiniLM with α=0.3, **0.2748** (deterministic). The BGE best is 0.2353, and α=1 equals dense (0.2261).
- **C4 corrected CV:** best is MiniLM features with 50 trees, 15 leaves and 25 negatives: 0.2661 on seed 42 and **0.2465** seed-averaged.
- **Draft selection (C1–C5; NOT frozen):**
  - The leader is **C5**, and it clearly beats every simpler candidate (all CIs exclude 0). Selected: **C5**.
  - C5 vs Dense-256: Δ +0.0463, CI [+0.0060, +0.0896].
  - Report: `outputs/a3/selection/selection_report.md`.
- **Conventions:**
  - The P0-21 canonical per-domain convention is applied, and both reports are regenerated.
  - New tests check that the per-domain values average to the headline. **`pytest tests`: 56 passed, 1 skipped.**
  - PROGRESS key numbers are corrected to 0.2261 / 0.2185.
- **Waiting for:** the user's review of `selection_report.md`, then `--freeze` and `PROTOCOL_A3.md`. No dev evaluation has been run.
