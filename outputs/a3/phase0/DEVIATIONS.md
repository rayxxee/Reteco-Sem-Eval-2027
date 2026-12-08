# A3 Deviation and Inconsistency Log

This file is the canonical record. It covers the eight inconsistencies listed in `A3_CLAUDE_CODE_PROMPT.md` §2 (P0-1 … P0-8) and every further deviation found in Phase 0 (P0-9 onwards). The existing A3 log `outputs/a3/deviations.md` (D1–D4) is kept unchanged and cross-referenced here.
Each entry gives: **finding → evidence → resolution (the canonical value from now on) → where the wrong value appears and must be corrected**.

---

## P0-1: Final A2 reranker hyperparameters: 50 trees / 31 leaves (not 200)
- **Evidence:**
  - All five `outputs/a2/checkpoints/proposed_lambdarank_seed{42..46}.txt` contain exactly 50 `Tree=` blocks, `[num_iterations: 50]`, `[num_leaves: 31]` and `max_feature_idx=26` (27 features).
  - CV winner: `outputs/a2/tables/cv_results_proposed.csv` row 1, `50,31,0.30257`. The `200,31` configuration is second at 0.30188.
  - Both 50 and 200 are on the grid; 50 wins.
  - Reproduction from these boosters gives 0.18749 (see `repro_check.csv`).
- **Resolution:** S5 = LambdaRank, **50 trees, 31 leaves**, learning rate 0.05, min_child_samples 5, feature/bagging fraction 0.8. The S3 boosters have 100 trees and 15 leaves, as the A2 text says.
- **Wrong values appear at:**
  - `src/a2/make_architecture.py:221` ("200 trees, 31 leaves") and `:288` ("Best: n_est=200") → A2 Figures 1–2;
  - `src/a2/ablations.py:4` (docstring) and `:82,101` (fallback 200);
  - `src/a2/rerank_a2.py:362–363` (`--resume` prints `n_est=200, leaves=15`, which are not the loaded models);
  - existing A3 `report/a3/slides/slides.tex:66` ("31 leaves, 100 trees").

  The A3 figures and slides will use the canonical value. A2 sources are not edited (rule 4); this log records the correction.

## P0-2: Ablation figure label "Full Proposed (0.185)"
- **Evidence:** 0.185 is the **seed-42** value 0.18455, not the 5-seed mean 0.18749. The A2 Fig. 3 bars also disagree with Table 5. For example, A3 No-Lexical is drawn at about 0.181 but the table says 0.2036. The caption describes orange A6/A7 bars that are not in the figure. The current `src/a2/ablations.py` no longer produces that label, so the figure in the A2 PDF came from an earlier version.
- **Resolution:** The A3 ablation figure (Phase 7) is generated from the 5-seed per-query outputs. It is a forest plot of paired Δ with CIs, with the reference line at the 5-seed mean.

## P0-3: "Within 1 SD" labels in A2 Table 5
- **Evidence:** `src/a2/csv_to_latex.py:150–154` assigns the fixed string "No (within 1 SD / CI spans zero)" to every row except Full and A5a. This is false for:
  - **A2 No-Dense:** Δ = −0.0557, which is about 2.9× the seed SD of 0.019;
  - **A6a Dense-512:** the paired CI [+0.0041, +0.0608] excludes 0 (`significance.csv`).

  Seed SD is not a significance test in any case.
- **Resolution:** In A3, each ablation is judged by (i) a paired per-query permutation test, a domain-stratified bootstrap CI and Holm correction, and separately (ii) seed stability, using the Phase 4 verdict rules. The A2 labels are not reused.

## P0-4: BM25 score: 0.01588 (our run) vs 0.0347 (A1 §8/§10)
- **Evidence:**
  - 0.0347 = mean(0.0237, 0.0574, 0.0230). These are the **official Lucene/pyserini BM25 dev numbers** published in `starter_kit/starter_kit/BASELINE_RESULTS.md`, hard-coded in `run_phase1.py:130–144`. No run in this repository produces 0.0347. pyserini and Java are not installed here.
  - 0.01588 is the starter-kit pure-Python `bm25.py` (k1 = 0.9, b = 0.4, `[A-Za-z0-9]+` tokens, no HTML or stopword removal). It is reproduced from the saved run and by re-running `bm25.py` from scratch (`repro_check.csv`, rows "BM25" and "BM25 (starter_kit re-run)").
  - The existing A3 `bm25_sanity.md` reached the same conclusion.
- **Resolution:** The canonical in-house BM25 is **0.01588 (starter-kit `bm25.py`)**. 0.0347 is cited only as "official Lucene BM25 (reported in BASELINE_RESULTS.md; not re-run)", classed as an external/approximate number.

## P0-5: Query/document length and Jaccard statistics
- **Evidence:** three incompatible conventions:
  1. **A1 EDA** (`run_phase2_eda.py`): `[A-Za-z0-9]+` tokens, dev queries only, a 5,000-document random sample. This produced the EDA figure (queries 161 / 100 / 173), and A1 Table 2 has the per-domain values permuted (173 / 112 / 100).
  2. **A2 audit** (`src/a2/run_audit.py`): whitespace tokens for lengths, `\w+` sets for Jaccard, train+dev, full corpus.
  3. **A1 text "Jaccard 0.01–0.05"**: hand-written prose (`run_phase2_eda.py:291`). The A2 figure "0.040–0.052 alphanumeric" has no backing file.
- **Resolution:** Recomputed with **one tokenizer**, the starter-kit `re.findall(r"[A-Za-z0-9]+", text.lower())` on raw text, over the **full corpus**, with train, dev and pooled queries reported separately. Jaccard is computed on token sets, gold vs 50 random documents per query with RandomState(42). Whitespace lengths are reported alongside, only to explain the older numbers. Output: `outputs/a3/phase0/dataset_stats.csv` / `.json`. These values supersede all earlier ones.
- *Values: see §Results below. Also P0-16 (maximum length) and P0-17 (year and gold counts).*

## P0-6: Library versions and hardware
- **Evidence:**
  - A1 reports lightgbm 4.3 / scikit-learn 1.5 / sentence-transformers 3.0 / torch 2.3 / pytrec-eval-terrier 0.5.6.
  - A2 (`outputs/a2/environment.txt`) reports Python 3.12.10, lightgbm 4.6.0, scikit-learn 1.8.0, pytrec_eval-terrier 0.5.10, sentence-transformers 6.1.0, torch 2.12.0.
- **Resolution:**
  - A3 is run in a venv on **Python 3.13.5** with the A2-pinned packages where wheels exist. Frozen in `env/requirements-lock.txt` and `env/system_info.txt`, and reported once in the paper.
  - A1/A2 versions are historical.
  - Version effect: per your instruction, LightGBM differences < 1e-3 would be treated as a likely version effect, logged here and not treated as bugs. **Observed: none.** Rankings are byte-identical (§Results).
  - All pinned versions had cp313 Windows wheels, so no version substitutions were needed. `pytrec_eval-terrier` stays at 0.5.10. `tokenizers` 0.23.3 was added, only for the subword-length statistic.

## P0-7: Two Overleaf projects
- A1: `overleaf.com/project/6acfc2274ca1204458ebdf73`
- A2: `overleaf.com/project/6af9dbc1b843f23a84f7cae7`
- **Open:** which project receives the A3 paper is **to be asked before Phase 8**. Nothing is assumed.

## P0-8: Architecture figure "Macro Recall: 67.4%" on the train path
- **Evidence:** `candidate_recall.csv`: union recall is **dev 0.6737** and **train 0.6680**. The label is hard-coded at `src/a2/make_architecture.py:198`, inside the training-side box.
- **Resolution:** The A3 architecture figure shows train 66.8% and dev 67.4%, each labelled.

---

## Additional deviations found in Phase 0

## P0-9: Upstream starter-kit scorer changed after A1
- `starter_kit` HEAD `069fd1bc` vs the copy in `RETECO_Submission_Code.zip`:
  - `bm25.py` and `BASELINE_RESULTS.md` are **identical**.
  - `scorer.py` now orders documents by **score (descending), ties broken by document ID (descending)**, as pytrec_eval / trec_eval do. It ignores the rank column, counts only the first occurrence of each document ID, and scores missing topics as 0.
  - `ir_metrics.py` changes are docstrings only.
- **Impact:** A2/A3 scoring uses pytrec_eval through `src/a2/eval_utils.py`, which already orders by score. A3 run writers must still emit scores that are strictly consistent with rank (no ties that disagree with rank order), so that the official scorer and our scorer agree. Phase 1 adds a test for this.

## P0-10: A2 (and existing-A3) train-CV uses pool-only qrels, which inflates CV nDCG
- **Evidence:** `src/a2/rerank_a2.py:149–154` builds `train_qrels` from `train_df[label > 0]`, i.e. only gold documents **inside the union pool**:
  - Out-of-pool gold documents are missing from the ideal DCG, so per-query nDCG is too high.
  - Queries with no gold in the pool are skipped (`if q in train_qrels`), so their 0 never enters the mean.

  `src/a3/first_stage_fusion.py:227–244` (existing A3) does the same.
- **Not leakage** (dev qrels are never used), but a **measurement bias**: it explains part of the CV-vs-dev gap (CV 0.30 vs dev 0.19 for S5), and it favours lower-recall pools in any CV comparison of pools.
- **Quantified:** see `cv_qrels_diagnostic.json` and §Results.
- **Resolution:** A3 CV (Phase 1 onwards) uses the **full official train qrels**, with every train query counted and domain-macro aggregation within each fold. The reported A2 CV numbers (0.3026 / 0.3003) are labelled "pool-only qrels (biased upward)".

## P0-11: Evaluator change D1 (existing A3) to `src/a2/eval_utils.py`
- **Evidence:** commit `1bf52a3` changed the A2 evaluator.
  - **Old behaviour:** any document with score exactly 0.0 was rewritten to `10000 − rank`, i.e. moved **above** all positively scored documents.
  - **New behaviour:** synthetic rank scores are used only when *all* scores for the query are 0.
- **Assessment:** the fix is correct. `phase0_repro.py` scores every run with both versions (the column `reproduced_legacy_eval` uses `git show 716d028:src/a2/eval_utils.py`).
- *Impact on published A2 numbers: see §Results.*

## P0-12: Seed SD convention
- A2 and the existing A3 report `np.std` with ddof = 0. From A3 onwards we report the **sample SD (ddof = 1)** and say so. Under that convention the A2 S5 value reads **0.18749 ± 0.02146** (reproduced; `repro_check.csv`, note on the "5-seed sd_ddof0" macro row).

## P0-13: Python 3.13 instead of 3.12
- Chosen by you (Phase 0 planning). Logged under P0-6.

## P0-20: Frozen CV folds (Phase 1)
- `data/splits/train_cv_folds.csv` holds `StratifiedGroupKFold(5, shuffle=True, random_state=42)` over the 73 official train queries.
- It uses the same input order as A2 (the unique (domain, query_id) in the row order of the A2 train feature matrix), so **the folds equal A2's folds** (asserted in `tests/test_a3h_cv.py`).
- Every fold contains all three domains: 4–5 queries per domain per fold.
- Every A3 candidate and reference system uses this file (A3_HYBRID_PLAN §2.1).
- Qid lists are in `data/splits/{train,dev}_qids_{domain}.txt`.

## P0-21: Conventions adopted in Phase 1
1. **Seed variation:** sample SD (ddof=1), captioned "sample SD over n seeds" (`src/a3/core.seed_stats`). CV variation: sample SD over the 5 folds and SE = SD/√5 (`fold_stats`).
2. **Corrected-CV aggregation**, as in hybrid §2.2: within each held-out fold, domain-macro over the **full** train qrels; then mean / SD / SE over the 5 folds. The Phase 0 diagnostic (P0-18) used a *query mean* within each fold. Both conventions give the same direction:

   | Train-CV nDCG@10 | Query mean per fold (P0-18) | **Domain-macro per fold (canonical from now on)** |
   |---|---|---|
   | Frozen Dense-256 | 0.22773 | **0.22609** |
   | S5 (50 trees, 31 leaves, A2 config) | 0.22137 | **0.21848** |

   The hybrid plan quotes 0.2277 / 0.2214, which are the query-mean values. Tables from Phase 2 onward use the domain-macro column. The model is unchanged: the new module reproduces 0.22137 exactly under the query-mean convention.

   **Canonical convention (confirmed by the user, 2026-12-08):**
   - **Headline:** domain-macro nDCG@10 within each held-out fold, then the mean over the 5 folds. Dense-256 = **0.22609**, S5 = **0.21848**.
   - **Per-domain columns:** the per-domain mean within each fold, then the mean over folds. The three domain values therefore average exactly to the headline. This is enforced by tests in `tests/test_a3h_cv.py` and `tests/test_a3h_selection.py`, within 1e-9.
   - Seed-averaged tables average these per-seed values over seeds.
   - **Footnote** wherever per-domain CV values appear: "per-domain CV = mean over folds of within-fold domain means".
   - Earlier drafts of `selection_report.md` used per-domain query means over all of a domain's train queries. Those were regenerated.
   - **Source of numbers:** the hybrid plan's 0.2277 / 0.2214 are superseded, because they came from the query-mean diagnostic in `cv_qrels_diagnostic.json`. The paper and slides take these numbers only from `results_macros.tex`, never from the plan text.
3. **Reproducible LightGBM:** `deterministic=True`, `force_row_wise=True`, `n_jobs=4` (`core.lgb_params`). This changes no numbers (item 2).
4. **`.gitattributes`:** `outputs/**/checkpoints/*.txt -text`. The checkpoints were re-checked out with LF, and `lgb.Booster(model_file=…)` now loads them natively (fixes P0-14). The CRLF-safe loader `core.load_booster` stays as a fallback.
5. **`tests/test_maxp.py`:** skips when the Colab MaxP embeddings are absent (hybrid §5.1). This is the only edit to a pre-existing test.

## CP2-1: Selection rule refined (decided by the user on 2026-12-08)
**When:** the rule was refined **after the C1–C3 train-CV, before any cross-encoder score exists and before any dev evaluation.**

**Reason:** the unpaired fold SE ignores the fold difficulty that all candidates share. With SE ≈ 0.03, the rule as written ("within 1 SE → simpler") tied every candidate and would have selected C1, which is below frozen dense when seed-averaged (`outputs/a3/cv/CV_REPORT.md`).

**Rule** (it replaces A3_HYBRID_PLAN §3 "within 1 SE"; implemented in `src/a3/selection.py`):
1. **Leader:** the candidate with the highest **seed-averaged** corrected-CV macro nDCG@10 (seeds 42–46, frozen folds; mean over seeds of the 5-fold mean of fold-level domain-macro nDCG@10).
2. **Paired comparison:** for each candidate simpler than the leader, in the order **C1 < C3 < C2 < C5 < C4**, compute the paired difference leader − simpler on the 73 train queries, using out-of-fold per-query nDCG@10 averaged over the 5 seeds. Estimate a **95% bootstrap CI** (10,000 resamples, stratified by domain; the statistic is the domain-macro mean difference).
3. **Choice:** go through the simpler candidates in simplicity order. The first one whose CI includes 0 is chosen. If the leader clearly beats all of them, the leader is chosen.
4. **Configurations:**
   - C1 uses the corrected best configuration, **50 trees × 15 leaves** with 50 negatives per query. This is the corrected-CV best of the A2 grid (A2 settings). The C1 grid's own seed-42 maximum was 50×7 with all negatives (0.2252); it is reported but not used.
   - C2–C5 use their best seed-42 grid configuration.
   - Every candidate is then scored by its seed-averaged CV.
5. **Dense-256 reference:** frozen Dense-256 is reported on the same folds in the selection table. Whatever is chosen, its dev result is reported as-is, even if it loses to dense.
6. **Freeze:** the selection is not frozen until the C4/C5 CV results exist. `selection_report.md` is shown to the user (checkpoint 4) before any dev run.

## CP2-2: Cross-encoder scores computed on Colab (torch gate; decided by the user on 2026-12-08)
- **No local torch.** A Colab notebook (`colab/a3h_ce_scoring.ipynb`) scores every union-pool (query, document) pair: train 13,882 + dev 6,150. Two models are used, `cross-encoder/ms-marco-MiniLM-L-6-v2` and `BAAI/bge-reranker-base`, on a free T4.
- **Why the union pool:** it contains each query's dense top-100, so "depth 100" holds. C4 (features) and C5 (interpolation) both need a score for every pool row.
- **Input definition:** identical to the prior team's `src/a3/cross_encoder.py`:
  - HTML stripped, whitespace collapsed, first 4,000 characters, for both query and document;
  - `max_length=512`, truncation `longest_first`;
  - raw logits (no sigmoid).
- **Integrity:** the notebook reads a hashed input bundle built locally (`src/a3/ce_inputs.py`). The returned `ce_scores.parquet` records the input hash, the model commit hashes and the GPU. It is rejected locally if anything mismatches.
- **Labels:** dev scores are computed in the same pass, but they carry no labels. They are not read until the frozen system is evaluated on dev.
- **Latency:** cross-encoder latency in the efficiency section is measured on a **T4 GPU**, not on this CPU, and is labelled as such.

## CP4-1: Nested CV for the selection-adjusted estimate (requested by the user, 2026-12-08)
- **Purpose:** `src/a3/nested_cv.py` gives a selection-adjusted estimate. It does **not** change the frozen selection.
- **Method:** the outer loop is the 5 frozen folds. The inner loop is leave-one-fold-out over the 4 training folds. Configurations are chosen by mean inner fold-macro nDCG@10, then refit on the 4 folds and scored on the held-out fold. Seed 42 only.
- **Reduced grids,** to keep the runtime short:
  - C2: λ ∈ {1, 2, 5} × 50 trees × leaves {7, 15, 31} × negatives {25, 50} (18 configurations; the selection grid had 108);
  - C4: CE set ∈ {MiniLM, both} × trees {50, 100} × leaves {7, 15, 31} × negatives {25, 50} (24 configurations; the selection grid had 81).
  - C1, C3 and C5 use their full selection grids.
- **Results** (`outputs/a3/selection/nested_cv.csv`; nested vs non-nested seed-averaged):

  | Candidate | Nested | Non-nested |
  |---|---|---|
  | C5 | 0.2557 | 0.2748 |
  | C4 | 0.2188 | 0.2465 |
  | C3 | 0.2144 | 0.2295 |
  | C2 | 0.2028 | 0.2238 |
  | C1 | 0.1885 | 0.2126 |
  | Dense-256 (frozen, nothing to tune) | 0.2261 | 0.2261 |

  Only C5 stays above Dense-256 after selection adjustment, and the candidate ranking is unchanged.

## CP4-2: Phase 2 runs not done locally (TODO(human))
- **A6** (512-token / MaxP features for the reranker) and **A7** (dense without the query prefix) need GPU/torch re-encoding, so they are not run.
- The A2 values are quoted from `outputs/a2/tables/ablations.csv` and labelled "A2 (not re-run)".
- The prior team's Dense-512 run is reported as a comparison system, not as A6.
- Colab notebooks already exist: `colab/a6_encode_512.ipynb` (prior team). Running them is TODO(human).
- **The A12 regularisation grid,** A8 and A13 are descriptive, as pre-registered.

## CP4-3: C1 configuration in the selection vs the full C1 grid best (post-freeze note, 2026-12-08)
- **The mismatch:** the frozen selection (b7e9f0c) used C1 = 50×15×50, the corrected best of the A2 grid (the user's instruction, CP2-1 item 4). The full C1 grid's best seed-42 configuration is 50×7 with all negatives (CV 0.2252 vs 0.2209).
- **Recomputation:** after the freeze, C5 − C1 was recomputed with 50×7×all, seed-averaged over 42–46, with the same OOF code and bootstrap.
  - Result: +0.0681, 95% CI [+0.0238, +0.1153], vs +0.0610 [+0.0194, +0.1050] with 50×15×50.
  - The seed-averaged CV of 50×7×all is 0.2049, lower than 0.2126 for 50×15×50.
- **Effect:** the selection is unchanged. The frozen artefacts were not modified; an addendum was appended to `selection_report.md`. Files: `src/a3/selection_addendum.py`, `outputs/a3/selection/addendum_c1_gridbest.{json,_oof.csv}`.

## CP5-1: Cross-encoder scored on the union pool for C4/C5 (decided before the scores existed, commit 367a094)
- **What changed:** the master prompt had a k ∈ {20, 50, 100} reranking-depth grid.
- **What we did:** C4/C5 use CE scores on the whole union pool (≤ 200 pairs/query), so the CE signal is available for every candidate.
- **Effect:** k is not a tuned parameter. The prior team's CE@20 runs remain as comparison systems.

## CP5-2: E1 (zero-shot CE reranking of Dense@100) added as a protocol extension
- **Systems:** E1-MiniLM and E1-BGE rerank the frozen Dense-256 top-100 by CE score alone. Nothing is trained or tuned.
- **When added:** pre-registered in `PROTOCOL_A3.md` (494e26d) before the dev evaluation.
- **Purpose:** they separate "the cross-encoder alone" from the selected interpolation.

## CP5-3: Prior-team file overwritten and restored (incident)
- **What happened:** commit e042a7f wrote our error taxonomy to `outputs/a3/error_taxonomy.md`, overwriting the prior team's file from 4dc6a66.
- **Fix:** commit ad7f856 restored the file byte-for-byte as a forward commit; no history was rewritten. Our taxonomy is now `outputs/a3/hybrid/error_taxonomy.md`.
- **Rule from then on:** all new outputs go under `outputs/a3/hybrid/` (and the `outputs/a3/{cv,selection,ablations,dev,ce}/` folders created by this work).

## CP5-4: Same-thread documents (post-hoc observation, not acted on)
- **Observation:** every dev query and 69/73 train queries have corpus documents whose id starts with the query's thread id. There are 24,591 in dev and 52,901 in train, and none is gold.
- **Decision:** not exploited in any system (it would be a dataset artefact). Reported in the error analysis.
- **Origin:** unknown, because TEMPO §3.2 does not describe them. TODO(human): check with the organisers or the TEMPO repo.

## F1-1: Verification pass on the manual error labels (final round, 2026-12-08)
- **What:** every manual label (36 false-positive ratings, 12 E-MULTIHOP) was re-reviewed against the criteria in `outputs/a3/hybrid/error_taxonomy.md`, reading the query, all gold documents and each false positive in full (not the 900-character packet snippets).
- **Recorded in** `outputs/a3/hybrid/errors/manual_labels.csv`: new columns `final_label`, `changed`, `rationale`, `verified`. The original `rating` column is kept.
- **Changes: 5 of 48 labels.**
  - 78710_1068 FP3: not → partially (on-topic GARCH background of the same specificity as the gold).
  - 168198_1227 FP2: partially → not (a table of contents has no usable content; consistent with the bibliography FP of 75646_1077).
  - 168198_1227 FP3: not → partially (generic raise advice, same level as FP1).
  - 70097_1088 E-MULTIHOP: yes → no (one gold alone answers; each gold is reached by query terms).
  - 101678_842 E-MULTIHOP: yes → no (two parallel sub-questions, not a chain).
  - One rationale corrected without a label change (79564_1066 FP3 does compare against an equal-weighted portfolio).
- **Effect:** relevant 11 → 11, partially 16 → 17, not 9 → 8; E-ANNOT queries 7 → 7; E-MULTIHOP 5 → 3 of 12; same-thread rated FPs (5) now 1 relevant / 3 partially / 1 not (was 1 / 2 / 2). **No retrieval metric changes**; only the manual-label macros (`\ManualFPPartially`, `\ManualFPNot`, `\ManualMultihop`) change.
- **Regenerated from files:** `src/a3/manual_labels_a3h.py` → `errors/manual_summary.csv` and the §4 table of `error_analysis_a3h.md`; `src/a3/make_tables_a3h.py` now reads `final_label`.
- **Wording:** paper, slides and README describe the procedure neutrally (criteria fixed before inspection, two passes, single annotation process, no inter-annotator agreement), and list it as a limitation.

## Cross-reference: existing A3 deviations (`outputs/a3/deviations.md`)
| ID | Summary | Phase 0 status |
|---|---|---|
| D1 | BM25-Clean baseline plus the eval_utils fix | Re-scored (`repro_check.csv`, "[existing A3]" rows). Evaluator fix: see P0-11. |
| D2 | Dense-512 pool with interpolation, residual and regularised LambdaRank, chosen by CV | Affected by P0-10 (pool-only CV qrels) and AUDIT X2 (early stopping on the validation fold). The name "Proposed-A3" is ambiguous (AUDIT X4). |
| D3 | bge-reranker-base run on Colab T4 | Cannot be regenerated locally (no CE cache). Re-scored from the saved runs only. |
| D4 | 6 of 13 domains for scaling | Re-scored from the saved runs with the iota/cardano/monero qrels downloaded in Phase 0. |

---

## P0-14: Windows CRLF checkout breaks loading of the LightGBM checkpoints
- **Finding:** `git ls-files --eol` shows the checkpoints as `i/lf w/crlf`. LightGBM rejects the CRLF text ("Model format error"), so `rerank_a2.py --resume` and `run_a6.py` cannot load the A2 boosters on a Windows clone with `core.autocrlf=true`.
- **Resolution:** Phase 0 loads them through `lgb.Booster(model_str=text.replace("\r\n", "\n"))`; files on disk are untouched. Phase 1 will add `.gitattributes` (`outputs/**/checkpoints/*.txt -text`).

## P0-15: "S5 seed 42 = 0.18455" is a misattribution
- **Evidence:**
  - The final seed-42 booster gives **0.17220**, which matches `ablation_per_query.csv` (0.17219).
  - 0.18455 appears in `CHANGES.md:77` as the **5-seed mean of an earlier, superseded S5 model** ("0.18455 ± 0.02259"). The final CV-tuned 50×31 model ("0.18749 ± 0.01919") replaced it.
  - The same stale model is described in `outputs/a2/ablation_notes.md:23` (quant 0.04162, law 0.19212, workplace 0.31990, macro 0.18455) and in `preliminary_verification.md:128`.
  - It is also the source of "Full Proposed (0.185)" in A2 Fig. 3 (P0-2).
- **Resolution:** The canonical per-seed S5 values are 0.17220 / 0.18956 / 0.17487 / 0.22397 / 0.17685 for seeds 42–46, giving a mean of 0.18749. 0.18455 is not used again. The A2 §7.3 statement "dev (0.18455 vs. 0.18749) remain within seed noise" compared two different models and is withdrawn.

## P0-16: Maximum document length is about 250k tokens, not "3,000+"
- **Evidence:** `dataset_stats.csv`. The longest document per domain is 257,823 / 272,490 / 251,936 alphanumeric tokens (quant / law / workplace), or 249,933 / 272,386 / 281,075 by whitespace.
- The A1 statement ("over 2,840 tokens"), the A2 statement ("max 3,000+") and the prompt's "max over 3,000" all understate this by about two orders of magnitude. The A1 EDA figure, whose axes run to about 250k, was correct.
- **Resolution:** Report the medians and the maximum from `dataset_stats.csv`.

## P0-17: Small count and rounding errors in A2 dataset facts
- **Year coverage:**
  - Train is 21/73 = **28.8%** (A2 says 28.4%).
  - Dev is 7/32 = **21.9%** (A2 says 21.5%).
  - The counts are the same, so this is a rounding or typing slip.
  - Year ranges appear in 0/105 queries, as A2 says.
- **Gold documents per query:**
  - **Dev:** 1–5, median 2. This is what the "1–5" range describes.
  - **Train:** up to **9** (workplace) and 6 (law). Median train gold count for law is 3.5.
- **Gold documents over 256 BGE subwords (dev), counted with the `[CLS]`/`[SEP]` special tokens included:**
  - quant 0/21, law **1/29**, workplace 23/29 (79.3%), matching `a6_gold_length.csv`. So the prompt's "no quant or law gold docs" is wrong by one: one law gold document is over the limit.
  - **12/29 workplace gold documents exceed 512 subwords**, so even Dense-512 truncates them.

## P0-18: Reversal of the A2 CV claim under correct qrels (quantifies P0-10)
On A2's own folds (`StratifiedGroupKFold(5, shuffle, rs=42)`; S5 retrained with the 50×31 configuration, reproducing 0.30257 exactly):

| Train-CV nDCG@10 (mean of 5 folds) | Pool-only qrels (A2) | Full train qrels |
|---|---|---|
| Frozen dense | 0.30035 | **0.22773** |
| S5 (50 trees, 31 leaves) | 0.30257 | **0.22137** |
| S5 − dense | +0.0022 | **−0.0064** |

12 of the 73 train queries (16%) have no gold document in the union pool. The A2 method silently dropped them. With correct qrels, **train-CV agrees with dev: S5 is below frozen dense**. The A2 sentence "S5 0.3026 ± 0.0722 vs dense 0.3003 ± 0.0829" is reported from now on only with the label "pool-only qrels (biased)". (`cv_qrels_diagnostic.json`)

## P0-19: Hardware description
`env/system_info.txt`: Intel 8th-gen mobile CPU (Family 6 Model 142), **4 physical / 8 logical cores**, 16.94 GB RAM, Windows 11 build 26300, no GPU. A1 and A2 said "8 CPU cores". That figure is the logical count and will be described as such.

---

## Results
All numbers come from `repro_check.csv`, `dataset_stats.csv` / `.json` and `cv_qrels_diagnostic.json`.

**Reproduction (P0-1, P0-4, P0-6, P0-11):**
- 251/251 claimed values reproduce, with maximum |Δ| = 1e-5. The boosters with 50 trees and 31 leaves reproduce S5 = 0.18749 exactly (P0-1).
- The starter-kit BM25 re-run reproduces 0.01588, with top-100 lists identical for 32/32 queries (P0-4).
- **There is no LightGBM version effect at all** (P0-6). Python 3.13 with LightGBM 4.6.0 gives byte-identical top-100 rankings to the saved A2 runs. The 1e-3 rule from your note was not needed.
- **The pre-D1 and post-D1 evaluators agree on every row**, so D1 changed no A2 number (P0-11).

**Dataset statistics (P0-5)**, canonical tokenizer `[A-Za-z0-9]+` on lowercased raw text. Values are quant / law / workplace:

| Statistic | quant | law | workplace |
|---|---|---|---|
| Document length, median (full corpus) | 157 | 149 | 149 |
| Document length, median (whitespace) | 151 | 145 | 145 |
| Dev query length, median | 161 | 100 | 173 |
| Train query length, median | 207.5 | 123.5 | 193 |
| All queries, median | 203.5 | 115 | 180 |
| Dev gold Jaccard, median | 0.115 | 0.147 | 0.124 |
| Dev random Jaccard, median | 0.078 | 0.076 | 0.088 |
| All-queries gold Jaccard, median | 0.111 | 0.132 | 0.122 |

- The dev query medians **equal the EDA figure exactly** (it used the same tokenizer on dev queries). **A1 Table 2 (173 / 112 / 100) is wrong**: its values are permuted between domains, and 112 matches nothing.
- **A1's "0.01–0.05" Jaccard is wrong.** A2's "0.109–0.132" is the all-queries `\w+` value, and it agrees with ours to within 0.002. A2's "0.040–0.052 alphanumeric" has no source and is withdrawn.
