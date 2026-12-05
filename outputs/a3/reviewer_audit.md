# Strict SemEval Reviewer Audit — Assignment 3 Paper (`report/a3/main.pdf`)

## Audit Scope
Inspected all 11 compiled PDF pages (via PyMuPDF `fitz` text extraction + PNG page renders), all 12 modular section sources (`report/a3/sections/*.tex`), all 6 generated booktabs tables (`report/a3/tables/*.tex`), all 7 figures (`report/a3/figures/*.pdf`), `report/a3/numbers.tex`, and `report/refs.bib`.

## Checks & Findings

| Check | Status before Fix | Finding & Action Taken | Status after Fix |
|---|---|---|---|
| **Missing refs / citations (`??`, `[?]`)** | PASS | Zero undefined references or citations in `main.log` or PDF text. | **PASS** |
| **All 7 figures & 6 tables referenced** | PASS | `fig:architecture`..`fig:pareto_latency` (Figs 1–7) and `tab:main_results`..`tab:errors` (Tables 1–6) all present and cited. | **PASS** |
| **Abstract word limit ($\le 200$ words)** | PASS | Expanded macro abstract word count = **170 words** ($\le 200$). | **PASS** |
| **No hardcoded primary metrics / `TODO`s** | PASS | Automated scan confirms 0 `TODO`/`TBD`/`???` tokens and 0 hardcoded primary metric literals across `main.tex` and all 12 sections. | **PASS** |
| **Claims vs statistical evidence** | PASS | Properly states `Proposed-A3 Full` (`0.3105`) vs `Frozen Dense-512` (`0.2711`) has $p_{\mathrm{raw}}=0.2010$, $p_{\mathrm{Holm}}=0.8039$ due to $n=32$ MDE (`0.0879`/`0.1218`); 8/12 primary comparisons survive Holm correction. Observations and Interpretations separated cleanly in Sections 7 & 8. | **PASS** |
| **Table 4 (`tab_scale_6domains.tex`) formatting** | **FIXED** | Page 8 rendered `nan` for Official BM25 missing columns (`R@10`..`MRR`) and truncated `0.0950` to `0.095` because pandas parsed `"N/A"` and floats on CSV read. Fixed `generate_figures_and_tables.py` (`keep_default_na=False, dtype=str`) -> now renders `N/A`, `0.0950`, `+0.0000` cleanly. | **PASS** |
| **Figure 7 (`fig4_pareto_latency.pdf`) label collision** | **FIXED** | Page 9 showed `MiniLM-CE@20` touching `Proposed-A3 Full` and `Dense+TempFilter` close to `A3 Residual`. Adjusted annotation offsets in `generate_figures_and_tables.py` -> cleanly separated. | **PASS** |
| **Line break after minus sign (`08_ablations.tex`)** | **FIXED** | Page 6 broke `a -` / `0.0657` across lines because `\AthreeAblNoCeDelta{}` was outside math mode. Wrapped in `$\AthreeAblNoCeDelta{}$`. | **PASS** |
| **Bibliography title capitalization (`refs.bib`)** | **FIXED** | Page 10/11 rendered `Lightgbm`, `Minilm`, `Bright`, `Rank-r1`, `bert` in lowercase under `plain.bst`. Added `{...}` casing guards to all 14 affected titles in `report/refs.bib`. | **PASS** |
| **Automated test coverage (`test_report_numbers.py`)** | **ADDED** | Added 4 A3 test functions verifying letters-only macros, CSV parity, zero hardcoded metrics/TODOs, and abstract <= 200 words without touching any A2 tests. | **PASS** |
