# A3 Progress Log

## Morning summary (updated 2026-12-08, final round: A3_FINAL_PROMPT Parts 1–7)

### Status
- **Branch `a3`:** all work committed; nothing pushed; `main` untouched.
- **Done:** Phases 0–11. The final round (Parts 1–7) was committed part by part, e72706c → 9085e0f.
- **Selected system:** **Proposed (final)** = 0.3 · minmax(Dense-256) + 0.7 · minmax(MiniLM cross-encoder logit), over the BM25@100 ∪ Dense@100 pool.
  - Frozen at b7e9f0c; protocol at 494e26d; single dev evaluation at 5c9c0b1.
  - Unchanged in this round: no new experiments, no re-selection, no frozen artefact touched.
- **Test set:** released 10–31 January 2027 (13 domains). Every number is a dev or CV number.

### Key numbers (dev: 32 queries, macro nDCG@10; CV: corrected, 73 train queries)

| System | Dev | CV (non-nested) | CV (nested, selection-adjusted) |
|---|---|---|---|
| Proposed (final) | 0.3041 | 0.2748 | 0.2557 ± 0.0366 |
| C4 | 0.2925 ± 0.0158 | 0.2465 | 0.2188 ± 0.0242 |
| Dense-256 | 0.2431 | 0.2261 | 0.2261 (nothing to select) |
| S5 (A2) | 0.1875 ± 0.0215 | 0.2029 | — |
| A3-v0 system (earlier exploratory iteration) | 0.3105 ± 0.0076 | — | — |

- **Proposed (final) vs Dense-256:** +0.061, 95% CI [+0.019, +0.111], p_Holm 0.013. Proposed (final) vs the A3-v0 system: −0.006, n.s.
- **A2-grid reversal:** 3/12 reranker configurations beat dense under pool-only CV scoring, and 0/12 under the corrected scoring.

### What changed in the final round
1. **Part 1, global decisions:**
   - Authors: Eiman Zahra, Muhammad Rayyan, Sadia Ahmad, Ahsan Haieder Zaidi, SEECS, NUST. The §1.1 spellings are used everywhere; §3 of the prompt spells two names "Sadia Ahmed" and "Ahsan Haider Zaidi", so the team should confirm.
   - A3-v0 naming.
   - Test-set note.
   - Manual-label verification pass: **5 of 48 labels changed** (DEVIATIONS F1-1). Only the manual-label macros changed in the paper (FP not 9→8, partially 16→17, E-MULTIHOP 5→3). No retrieval metric changed.
2. **Part 2, paper:**
   - All 12 sections and the appendix rewritten.
   - References verified (`paper/BIB_VERIFICATION.md`).
   - ACL style files included.
   - 9 new generated tables and the pipeline figure.
   - `predict_final.py`, a frozen scoring step that reproduces the dev run.
   - A self-contained Overleaf zip.
3. **Part 3, slides:** 18 main slides plus 4 backup, a four-speaker split, notes on every main slide (about 13 min), and a self-contained zip.
4. **Part 4, demo:** naming, scripted-mode banner and neutral wording. The bundle was rebuilt, AppTest passes 3/3, and the screenshots were refreshed.
5. **Part 5:** `README_A3.md`, `run_all_a3h.ps1`/`.sh`, `MANIFEST.sha256` (`make_manifest --check`) and `HYGIENE_PROPOSAL.md` (no removals).
6. **Part 6:**
   - `consistency_check.py` passes all checks.
   - pytest: 66 passed, 1 skipped.
   - `FINAL_CHECKLIST.md` written.
   - `SELF_REVIEW.md` written; two of its points were fixed in the paper.

### Only a human can do these
1. Compile `paper/overleaf_upload.zip` and `slides/overleaf_upload.zip` on Overleaf (pdfLaTeX). No TeX was available locally.
2. Check the paper's page count (8 pages of main text) and overfull boxes. If it is over, move `tab:external` and then `tab:selection` to the appendix.
3. Rehearse the talk with the speaker split.
4. Optional: record the demo (`demo/a3h/DEMO_SCRIPT.md`).
5. Push the `a3` branch.
6. Confirm the author-name spellings (see item 1 above).
7. Decide on the items in `outputs/a3/HYGIENE_PROPOSAL.md`. These include the tracked corpus copy `test_hf_download/` (50 MB, CC BY-SA) and `bin/tectonic.exe` (48 MB).

### Still open from earlier (unchanged)
- Dense-256 encoding latency (needs torch).
- A6/A7 on Colab (H4 untested).
- Origin of the same-thread documents: ask the organisers.

### Problems found (all recorded)
1. **A file from the A3-v0 iteration was overwritten and then restored** (DEVIATIONS CP5-3; e042a7f → ad7f856). New outputs now live in `outputs/a3/hybrid/`.
2. **The first dev_eval crashed** on FT-BGE filenames. Fixed and re-run with identical results.
3. **Wrong count in the Phase 4 entry:** 5/10 should be 6/10. Corrected in the Phase 5 entry.
4. **Same-thread documents** (CP5-4). They do not change any conclusion.
5. **C1 configuration mismatch.** Resolved by the addendum, CP4-3.
6. **Score ties in the rebuilt dev run.** `predict_final --check-dev` found two queries where exact score ties (duplicate documents) are ordered differently in the file. pytrec_eval breaks ties by document id, so the evaluated top 10 is identical. The check compares in evaluator order.

---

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

## Checkpoint 4: selection frozen (2026-12-08)
- **Selection:** approved by the user and frozen: **Proposed (final) = C5**, Dense-256 + MiniLM cross-encoder at α=0.3. Commit `b7e9f0c`.
- **Pre-registration:** `outputs/a3/PROTOCOL_A3.md`, committed at `494e26d` before any A3 dev evaluation. It records the hypotheses, the dev system list, the Holm families and the ablation list.
- **Nested-CV estimate:** requested by the user and running (`src/a3/nested_cv.py`). It does not change the selection.

## Checkpoint 5: the single dev evaluation (2026-12-08)
- Run with `python -m src.a3.dev_eval`.
- **Outputs:**
  - `outputs/a3/dev/per_query.csv`: 22 systems, every seed;
  - `outputs/a3/dev/runs/`: runs written by this harness, validated;
  - `outputs/a3/dev_eval.log`.
- **Crash re-run:** the first invocation crashed on a wrong prior-team file name (FT-BGE) after scoring the other systems. The re-run scored the same systems with identical results. No system or configuration changed.
- **S5 retrained in the A3 harness reproduces the published A2 S5 dev runs exactly**, seed by seed (0.1875 ± 0.0215).

**Dev nDCG@10 (macro; mean ± sample SD over seeds where seeded):**

| System | Dev | quant | law | workplace |
|---|---|---|---|---|
| Prior-team-A3 system (possibly dev-informed) | 0.3105 ± 0.0076 | 0.1147 | 0.3930 | 0.4237 |
| FT-BGE hard negatives (prior; 3 seeds) | 0.3059 ± 0.0039 | 0.1046 | 0.3781 | 0.4349 |
| **Proposed (final)** (deterministic) | **0.3041** | 0.1316 | 0.4174 | 0.3632 |
| CE-MiniLM@20 over Dense-512 (prior; k chosen on dev) | 0.3032 | | | |
| C4 | 0.2925 ± 0.0158 | | | |
| E1-MiniLM (ours, zero-shot over Dense-256 top-100) | 0.2861 | | | |
| Dense-512 (prior) | 0.2711 | | | |
| Dense-256 | 0.2431 | 0.0919 | 0.3697 | 0.2676 |
| C2 | 0.2430 ± 0.0290 | | | |
| E1-BGE | 0.2243 | | | |
| C3 | 0.2154 ± 0.0107 | | | |
| C1 | 0.1982 ± 0.0259 | | | |
| S5 | 0.1875 ± 0.0215 | | | |
| TF-IDF | 0.1474 | | | |
| BM25-Clean | 0.1376 | | | |
| S3 | 0.0541 | | | |
| BM25 | 0.0159 | | | |
| S1 (random and length priors) | 0.0000 | | | |

**Primary Holm family** (domain-macro Δ, 95% domain-stratified bootstrap CI, sign-flip permutation p, Holm):

| Comparison | Δ | 95% CI | p_Holm |
|---|---|---|---|
| Proposed (final) vs Dense-256 | +0.0610 | [+0.0193, +0.1115] | **0.013** (W/T/L 12/18/2; 12 both-zero) |
| Proposed (final) vs S5 | +0.1166 | | 0.0015 |
| Proposed (final) vs S3 | +0.2500 | | 0.0006 |
| Proposed (final) vs BM25 | +0.2882 | | 0.0006 |
| Dense-256 vs BM25 | +0.2272 | | 0.0006 |
| Proposed (final) vs Dense-512 | +0.0330 | [−0.0145, +0.0875] | 0.24 (n.s.) |

**Observations:**
- H6 is supported on dev. The dev Δ vs Dense-256 (+0.061) matches the train-CV estimate (+0.046).
- The ranking of the candidates on dev (C5 > C4 > C2 > C3 > C1) is the same as their corrected-CV ranking.
- The prior team's systems are within about 0.01 of Proposed (final). They are possibly dev-informed and not significantly different (secondary family; see the Phase 3 statistics).

## Phase 3: results and statistics (2026-12-08)
- **Code:** `src/a3/stats_a3h.py` and `src/a3/results_a3h.py`.
- **Outputs** (`outputs/a3/hybrid/results/`): `main_table.csv` (dev metrics plus corrected train-CV), `significance.csv` (both Holm families as pre-registered), `robustness_long.csv` / `robustness_summary.csv`, `variance.csv`, `subgroups.csv`, `cv_per_query_all.csv`.
- **Primary family:** unchanged from checkpoint 5.
  - Proposed (final) beats Dense-256, S5, S3 and BM25 (all p_Holm ≤ 0.013).
  - Dense-256 beats BM25.
  - Proposed (final) vs Dense-512 is n.s. (+0.033, p_Holm 0.24).
- **Secondary family** (27 tests, Holm):
  - Significant: Proposed (final) > C1 (+0.106, p_Holm 0.029) and > BM25-Clean (+0.167, 0.003); A5a BM25@50 pool < S5 (−0.135, 0.005).
  - Not significant: everything else, including the comparisons with the prior team's best systems (Δ −0.006 to +0.001) and with C4 (+0.012).
- **Robustness** (signs over domains × metrics × dev/CV × seeds):
  - Proposed (final) > Dense-256: positive in **16/16 dev and 14/16 train-CV** cells.
  - Proposed (final) > S5: 96/96 dev and 93/96 CV.
  - S5 < Dense-256: 65/80 dev and 61/80 CV.
  - **The main conclusions hold on both evidence sources.**
- **Corrected train-CV next to dev:**

  | System | Dev | Train-CV |
  |---|---|---|
  | Proposed (final) | 0.3041 | 0.2748 |
  | C4 | 0.2925 | 0.2465 |
  | E1-MiniLM | 0.2861 | 0.2572 |
  | Dense-512 | 0.2711 | 0.2087 |
  | Dense-256 | 0.2431 | 0.2261 |
  | S5 | 0.1875 | 0.2029 |

## Phase 4: ablation interpretation (2026-12-08)
- **Code:** `src/a3/ablation_interp_a3h.py`.
- **Outputs:** `ablation_table.csv` (verdicts by the master-prompt rules), `feature_importance.csv` (gain plus exact TreeSHAP via LightGBM `pred_contrib`, 5 seeds; no `shap` install), `coverage.csv`, `a13_year_subset.csv`.
- **Verdicts:**
  - **Consistent contributor:** the union pool vs BM25@50 (A5a: −0.135 dev, −0.075 CV; pool recall explains it).
  - **Weak / suggestive** (right sign everywhere, CI includes 0): dense features (A2: −0.056, 3/3 domains, 5/5 seeds; CI upper bound +0.002), the listwise objective (A4), lexical features (A3; dev and CV disagree in sign), the non-dense features (A10a), and for Proposed (final): the dense anchor (P_CEonly −0.021), MiniLM over BGE (P_BGE −0.028), and the union over the Dense@100 pool (P_densepool +0.014).
  - **Inconclusive / inactive:** temporal features (A1, A10b; a query-year match fires on 3.3% of dev pairs, and only 7/32 dev queries contain a year), the Dense@100 vs union pool (A5b), and the negative-sampling ratio (A11).
- **A13** (descriptive, n = 7 dev / 21 train): removing the temporal features does not hurt on year queries (dev 0.175 → 0.183; CV 0.110 → 0.111).
- **Feature importance:**
  - S5 relies mainly on `dense_score_norm`, `dense_rank`, `tfidf_cosine` and `len_doc` (a document-length shortcut ranks 4th by SHAP).
  - In C4, the MiniLM features rank 2nd, 4th and 5th by SHAP.
  - The SHAP regression analysis (Phase 5) shows `len_doc` among the top features pushing gold down in 5 of the 10 queries where S5 < Dense.
- **Post-hoc** (pre-registered ablation, but it suggests a variant): restricting Proposed (final) to the Dense@100 pool gives dev 0.3180 (+0.014, n.s.). It is not adopted; Proposed (final) stays frozen.

## Phase 6: comparison and efficiency (2026-12-08)
- **Code:** `src/a3/comparison_a3h.py` and `src/a3/efficiency_a3h.py`.
- **Outputs:** `outputs/a3/hybrid/results/{external_comparison,efficiency}.csv`, and `outputs/a3/hybrid/references_verified.bib` (TEMPO entry).
- **Internal (direct) comparison:** all systems are evaluated in one harness on identical data and qrels (Phase 3 tables).
- **External comparison, verified by web fetch / local files** (none from memory):
  - **Official RETECO BM25** (v1.1, dev; starter kit `BASELINE_RESULTS.md`): quant 0.0237, law 0.0574, workplace 0.0230, **3-domain macro 0.0347** (direct). This is exactly A1's "BM25 0.0347". Our harness BM25 (starter-kit Python BM25) is 0.0159. Both are now explained (P0-4).
  - **TEMPO paper** (arXiv:2601.09523v1, Table 3): **approximate** only, because it uses the v1.0 corpus before deduplication, all queries, and an unstated split.
    - 3-domain macro values computed here: BM25 0.071, BGE 0.236, E5 0.269, SFR 0.297, ReasonIR 0.291, Rader 0.326, DiVeR 0.367.
    - Proposed (final), 0.304 on dev, sits between dense retrievers and the best reasoning retrievers, but is not directly comparable.
  - **Same-thread documents:** TEMPO §3.2 describes hard negatives built from GPT-4o-generated Google queries. It does not describe documents from the question's own thread, so their origin is **TODO(human)** (ask the organisers or check the TEMPO repo).
- **Efficiency:**
  - LightGBM rerankers: about 4 ms/query on CPU; training on all 73 queries takes 0.4 s; S5 has 1,550 leaf values.
  - Proposed (final): the interpolation costs about 3 ms/query, but it needs MiniLM scores (22.7M parameters, frozen). On a T4 they take 6.5 ms/pair: about 1.26 s/query for the union pool (192 pairs) or 0.65 s for the dense top-100.
  - BGE-reranker (278M parameters): about 5.9 s/query.
  - Dense encoding cost is TODO(human), because it can't be measured without torch.

## Phase 7: figures (2026-12-08)
- **Code:** `src/a3/make_figures_a3h.py`. It reads only the committed output files.
- **Output:** 11 figures in `outputs/a3/hybrid/figures/` as vector PDF plus PNG previews, with captions in `captions.md` / `captions.json`.
- **The figures:** main results with bootstrap CIs, per-domain bars, pool recall ceilings, ablation forest plot, A8 learning curve, per-query Dense-vs-S5/Proposed scatter, error categories, TreeSHAP, seed stability, quality vs latency, and the old-vs-corrected CV-grid heatmap.
- **Palette:** a categorical palette checked with the dataviz validator (CVD and normal-vision checks pass for every adjacent pair used). The contrast WARN is relieved by legends and direct labels.
- **Colour follows the system** in every figure: Dense-256 blue, Proposed (final) orange, S5 aqua, C4 yellow, E1-MiniLM magenta, prior team green.
- **Layout:** every figure was rendered and inspected for label collisions; fixed where found.
- **Captions** state n, seeds and what the error bars show.
- **Not drawn:** the dense-encoding latency (TODO(human), needs torch), so the trade-off figure shows reranking latency only.

## Phase 5: error analysis write-up (2026-12-08)
- **Write-up:** `outputs/a3/hybrid/error_analysis_a3h.md`. It covers counts by category × domain × system, regressions with SHAP and the score decomposition, examples with CC BY-SA attribution, the manual labels (**annotated by Claude, needs human verification**) and dataset artefacts.
- **Key points:**
  - 6–7 of 32 dev queries are unrecoverable by any reranker (no gold in the pool).
  - S5's extra failures are all ranking failures (3 demoted from Dense's top 10).
  - Proposed (final) fixes 2 of Dense's E-RANK failures and introduces none.
  - Its 2 regressions vs Dense: one is caused by the CE term (106440_824); in the other, a multi-gold query loses its second gold.
- **Correction to the Phase 4 entry above:** `len_doc` is among the top-3 SHAP features pushing gold down in **6/10** S5 < Dense regressions, not 5/10. The dense features appear in 8/10.
- **New DEVIATIONS entries:** CP5-1 (CE on the union pool), CP5-2 (E1 extension), CP5-3 (the overwrite incident), CP5-4 (same-thread documents).

## Selection addendum (2026-12-08, after the freeze; requested by the user)
- **What was checked:** C5 vs the full C1 grid's seed-42 best (50×7, all negatives), seed-averaged. C5 − C1 = +0.0681 [+0.0238, +0.1153], CI excludes 0.
  - That configuration's seed-averaged CV is 0.2049, below 0.2126 for the 50×15×50 used in the selection.
  - The recheck reproduces the frozen step exactly.
- **Outcome:** the selection is unchanged. The frozen artefacts were not modified; the addendum is appended to `selection_report.md`, and the change is logged as DEVIATIONS CP4-3.

## Phase 8: paper draft (2026-12-08)
- **Numbers:** `src/a3/make_tables_a3h.py` → `paper/results_macros.tex` (777 macros) and `paper/tables/{main_results,significance_primary,selection,ablations}.tex`.
- **Draft:** `paper/main.tex` plus `paper/sections/*.tex`, following the brief's 12-section structure. Every number comes from a macro. Figures are copied to `paper/figures/`. `paper/refs.bib` is copied from the A2 `report/refs.bib`; only the TEMPO entry was re-verified (TODO(human): verify the rest).
- **Static check** (no LaTeX installed): 0 undefined macros, 0 undefined `\cref`s, 0 missing BibTeX keys, no hand-typed result numbers.
- **Not done (TODO(human)):**
  - compile on Overleaf (`acl.sty` from the ACL template; check the page limit and overfull boxes);
  - `paper/overleaf_upload.zip`;
  - author names;
  - appendix environment / grid tables;
  - consistency_check.py (Phase 10);
  - slides and demo (Phase 9).

## Nested CV: selection-adjusted estimates (results of commit 883e17f)
- **Method:** the outer loop is the 5 frozen folds; the inner loop is leave-one-fold-out over the 4 training folds. Seed 42.
- **Grids:** C2 and C4 use reduced grids (DEVIATIONS CP4-1).
- **Status:** these values do not change the selection.
- **Macros:** `\Cand<X>Nested`, `\Cand<X>NestedSE`, `\Cand<X>CVSeedAvg` and `\Cand<X>NonNestedSFortyTwo` in `paper/results_macros.tex`.

| Candidate | Nested CV (SE over folds) | Non-nested, seed 42 | Non-nested, seed-avg (selection) | Grid size |
|---|---|---|---|---|
| C5 | **0.2557** (0.0366) | 0.2748 | 0.2748 (deterministic) | 22 |
| C4 | 0.2188 (0.0242) | 0.2661 | 0.2465 | 24 (reduced) |
| C3 | 0.2144 (0.0276) | 0.2461 | 0.2295 | 297 |
| C2 | 0.2028 (0.0258) | 0.2382 | 0.2238 | 18 (reduced) |
| C1 | 0.1885 (0.0207) | 0.2252 | 0.2126 | 27 |
| Dense-256 | 0.2261 | 0.2261 | 0.2261 | (no tuning) |

- **Selection cost:** choosing the configuration costs 0.02–0.05 CV points for every candidate.
- **C5 stays above Dense-256** (+0.030 nested); every other candidate falls below it once selection is accounted for.

## Same-thread documents: reproducible census and sensitivity check (2026-12-08)
- **Code:** `src/a3/thread_docs_a3h.py` now regenerates `outputs/a3/hybrid/errors/thread_docs.csv`. The output is identical to the committed file, which earlier came from an inline analysis.
- **Sensitivity** (post-hoc, not a system), in `thread_sensitivity.csv`: dev macro nDCG@10 after removing same-thread documents from each saved run.

  | System | As reported | Same-thread removed |
  |---|---|---|
  | Proposed (final) | 0.3041 | 0.3375 |
  | E1-MiniLM | 0.2861 | 0.3119 |
  | C4 | 0.2925 | 0.3069 |
  | Dense-256 | 0.2431 | 0.2622 |
  | S5 | 0.1875 | 0.2103 |

- **Effect:** every system loses some score to these documents. The ranking is the same either way, and the Proposed (final) − Dense-256 gap is +0.061 as reported and +0.075 without them.
- **Manual ratings:** 5 of the 36 rated false positives are same-thread documents (1 relevant, 2 partially, 2 not). One is a copy of the question itself (181803_1211), and one is the article quoted in the thread (70097_1088, rated relevant). So "never gold" partly reflects missing judgments, not just irrelevance.

## Phase 8: paper (completed locally, 2026-12-08)
- **Additions** to the draft:
  - the formal anchored/residual C2 equation;
  - hardware, software versions and compute cost (all as macros: `\Env*`, `\CE*`);
  - a leakage-protocol paragraph;
  - the search-space table (`paper/tables/grids.tex`, generated);
  - the nested-CV and same-thread sensitivity results in the text;
  - all 11 figures referenced with `\cref`;
  - an appendix with figures, grids and the reproducibility/deviation summary.
- **Overleaf:** `src/a3/make_overleaf_zip.py` → `paper/overleaf_upload.zip` (32 files; it regenerates the macros first). Upload instructions are in `paper/README_OVERLEAF.md`.
- **Checks:** static check passes (0 undefined macros, 0 undefined refs, 0 missing bib keys; the only literal decimal is the 0.05 threshold). The abstract is 142 words (limit 200).
- **Still TODO(human):** compile on Overleaf with `acl.sty`; author names; page-limit and overfull-box check; verify the inherited bib entries.

## Phase 9: slides and demo (2026-12-08)
- **Slides** (`slides/main.tex`, Beamer 16:9): 16 main frames (incl. title) and 4 backup frames (full tables, latency), with speaker notes on 14 frames.
  - Numbers come only from `paper/results_macros.tex`; figures are re-used from `paper/figures/`; tables come from the generated `paper/tables/*_body.tex`.
  - Static check: 0 undefined macros, 0 missing figures or inputs, 0 hand-typed numbers.
  - **TODO(human):** compile (no LaTeX locally), set author names and the speaker split (`\speaker{Speaker A..D}` placeholders).
- **Demo** (`demo/a3h/`, Streamlit; the prior team's FastAPI demo in `demo/` is untouched):
  - `build_bundle.py` → `data/bundle.json` (1.3 MB; no document text). It asserts that retrained S5 = published seed-42 run (max |Δ nDCG| 0) and that the Proposed (final) scores match the committed run.
  - `app.py` offers curated cases (3 success/mixed, 3 failures from the error analysis), dev queries by domain, and custom queries.
    - Custom queries are honestly redirected to the nearest dev query, because live mode needs torch.
    - The page shows a scripted-mode banner, E-RECALL warnings, metrics, side-by-side top 10 with gold and same-thread markers, and the Proposed (final) score decomposition with S5 features and TreeSHAP.
  - Tests: `streamlit.testing` AppTest passes for all three modes with no exceptions.
  - Screenshots: 4 in `demo/a3h/screenshots/`, captured with system Edge via the DevTools protocol (`screenshot.py`; no Playwright download) and with corpus snippets hidden.
  - Docs: `README.md`, `DEMO_SCRIPT.md` (3.5 min; its claims are checked against the bundle) and `requirements.txt`.
- **Install:** `streamlit` 1.68.0 (+ altair) was installed into `.venv` for the demo. It was explicitly requested, and the download is small (no torch).
- **TODO(human):** optional screen recording (steps in `DEMO_SCRIPT.md`).
