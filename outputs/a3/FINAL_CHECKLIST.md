# A3 final checklist (2026-12-08, branch `a3`)

Each row maps an item of the Assignment 3 brief to its evidence and status. The rows follow the submission checklist and §§1–8 of the brief.

**Status codes:**
- **done**: complete and checked.
- **done\***: complete, with a documented limitation.
- **human**: only a person can do it.

All results are on the dev split. The official test set (13 domains) is released during the evaluation phase, 10–31 January 2027.

## Submission checklist

| # | Brief item | Status | Evidence |
|---|---|---|---|
| 1 | Completed primary experiments | done | Selection: `outputs/a3/selection/` (frozen at b7e9f0c). Single dev evaluation: `outputs/a3/dev/` (5c9c0b1). Corrected CV: `outputs/a3/cv/`. Nested CV: `outputs/a3/selection/nested_cv.csv` |
| 2 | All comparison systems reported | done | 22 systems in `outputs/a3/hybrid/results/main_table.csv`, shown in paper `tab:main` and `tab:perdomain`. They cover random and length (S1), BM25, TF-IDF, Dense-256, S3/S5 (A2), C1–C4, E1, and the A3-v0 systems (re-scored) |
| 3 | Ablations completed and interpreted | done\* | `outputs/a3/hybrid/results/ablation_table.csv` and paper `tab:ablations` give the hypothesis, Δ, CI, p_Holm and verdict for each ablation. Coverage: `coverage.csv`. SHAP: `fig:shap`. Learning curve: `fig:learning`. A6/A7 (512 tokens, query prefix) were not run because they need GPU re-encoding (DEVIATIONS CP4-2), so H4 is untested |
| 4 | Quantitative error analysis with representative examples | done | `outputs/a3/hybrid/error_analysis_a3h.md`, `errors/error_counts.csv` and `errors/manual_summary.csv`. The taxonomy was fixed before inspection (e042a7f). Paper §7 has 4 examples; appendix `app:examples` has 2 more |
| 5 | Comparison with baselines and relevant work | done | Paper §8 and `tab:external`, with each comparison marked direct, approximate or not comparable. Source: `outputs/a3/hybrid/results/external_comparison.csv` |
| 6 | Official and secondary metrics reported consistently | done | nDCG@10 (official, domain-macro) plus R@10, MAP@10, MRR and R@100, all from one evaluator (`src/a3/metrics.py`, pytrec_eval). Tables use 4 dp and the text uses 3 dp |
| 7 | Repeated-run or statistical reliability analysis | done | 5 seeds for the seeded systems. Permutation tests and stratified bootstrap with Holm correction in two families (`tab:primary`, `tab:secondary`). MDE80, variance decomposition (`tab:variance`), sign robustness and subgroups (`tab:subgroups`) |
| 8 | Clear findings, limitations and threats to validity | done | Paper §9 (observations kept separate from hypotheses; negative results; threats including the test set and single-pass annotation) and §10 |
| 9 | Paper-style LaTeX/Overleaf report | done\* / human | `paper/overleaf_upload.zip` (self-contained, ACL style, 12 sections, appendix). It has not been compiled locally because no TeX is installed: compile it on Overleaf and check the page count |
| 10 | Reproducibility package (code, configurations, results) | done | `README_A3.md`, `run_all_a3h.ps1`/`.sh`, `configs/a3/hybrid/`, `env/requirements-lock.txt`, `MANIFEST.sha256`, `src/a3/predict_final.py` |
| 11 | Presentation slides | done\* / human | `slides/overleaf_upload.zip`: 18 main slides plus 4 backup, speaker notes on every main slide (about 13 min), and a four-speaker split. Compile and rehearse |
| 12 | Working demo or recorded fallback | done | `demo/a3h/` (Streamlit, scripted mode). AppTest passes in all 3 modes. Screenshots are in `demo/a3h/screenshots/` and the walkthrough is `DEMO_SCRIPT.md`. A video recording is optional (human) |
| 13 | Consistent references, tables, figures and cross-references | done | `python -m src.a3.consistency_check` passes all checks: macros equal a fresh regeneration; every reference and citation resolves; every float is cited; no literal numbers; authors, banned strings and test-set note. References were verified in `paper/BIB_VERIFICATION.md` |

## Brief §§1–8

| § | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Configurations, splits, preprocessing, settings, seeds, hardware, cost | done | Paper §5, `tab:env`, `tab:grids`, `tab:efficiency` |
| 1 | Predictions, checkpoints, logs, configurations preserved | done\* | `outputs/a3/dev/runs/*.trec`, `outputs/a3/cv/logs/`, `outputs/a3/registry/`, `configs/a3/hybrid/`. Proposed (final) has no trained weights: `selection.json` and the pinned public models define it. The seeded LightGBM comparison systems are deterministic retrains (`tests/test_a3h_determinism.py`), and their weights are not stored. `outputs/a3/checkpoints/` holds the A3-v0 models |
| 1 | Deviations explained | done | `outputs/a3/phase0/DEVIATIONS.md` (including F1-1, the manual-label verification pass), summarised in paper `app:deviations` |
| 2 | Measurement separated from interpretation; tables vs figures | done | §6 reports measurements and §9 interprets them; 12 figures, 15 tables |
| 2 | Conclusions across seeds, subsets and measures | done | §6 robustness, variance and subgroups paragraphs |
| 3.1 | Restated hypotheses, consistent/weak/negative, interactions, variance/leakage/coverage | done | §7.1 and `tab:ablations` (verdict rules in §7) |
| 3.2 | Categories first, FP/FN/regressions, factors, quantified, annotation/shortcuts/artefacts | done | §7.2: taxonomy at e042a7f, regressions, length shortcut (SHAP), same-thread artefact, possible missing judgments |
| 4 | Simple, classical and pretrained baselines; same split/metric; trade-offs; comparability classes | done\* | §8, `tab:external`, `tab:efficiency`. Dense-256 encoding latency was not measured because torch is not installed locally |
| 5 | Strongest finding, design choices, negative results, observed vs hypothesised, limitations, next steps | done | §9 |
| 6 | 12-section paper; BibTeX, maths, labelled floats, cross-references | done | `paper/main.tex` and `sections/`; equations eq:minmax–eq:macro |
| 7.1 | Presentation content (problem → conclusion) | done | `slides/main.tex` |
| 7.2 | Demo: workflow, success and failure cases, output explanation, mode stated, fallback, no private data | done | `demo/a3h/`. The banner reads "Scripted mode (saved runs and cached cross-encoder scores)". The corpus is not bundled |
| 8 | Code, configurations, environment, splits, predictions/logs/tables, checkpoint or redistribution note, README, slides/demo | done | `README_A3.md` §Data explains why the corpus and embeddings are not redistributed. There is no checkpoint to redistribute for Proposed (final): it is training-free and uses pinned public models. LightGBM systems are retrained deterministically |

## Only a human can do these

1. Compile `paper/overleaf_upload.zip` and `slides/overleaf_upload.zip` on Overleaf with pdfLaTeX.
2. Check the paper's page count (8 pages of main text) and any overfull boxes. If it is over the limit, `tab:external` and `tab:selection` are the first candidates to move to the appendix.
3. Rehearse the talk (about 13 minutes plus the demo) with the speaker split in the slides.
4. Optional: record the demo (`demo/a3h/DEMO_SCRIPT.md`).
5. Push the `a3` branch.
