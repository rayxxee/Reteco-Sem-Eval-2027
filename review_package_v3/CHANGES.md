# CHANGES — review_package_v3

Generated: 2026-11-15T12:12:51

## Numerical corrections (old → new)

| Item | Old value | New value | Source |
|------|-----------|-----------|--------|
| A6c MaxP macro nDCG@10 | 0.09989 | 0.23127 | Bug fix: added 256-token fallback for docs with no chunks |
| Dense512 macro nDCG@10 | 0.27669 | 0.27110 | Domain-macro convention (mean-of-domain-means, not per-query mean) |
| Dense256 macro nDCG@10 | 0.24783 | 0.24311 | Domain-macro convention |
| A6b macro nDCG@10 | 0.22046 | 0.21505 | Domain-macro convention |
| A6a Holm p-value | 0.6064 | 0.7580 | 14-test Holm family (was 13) |
| Proposed vs Frozen Dense Holm p | 0.5411 | 0.8117 | 14-test Holm family |
| Benchmark timing total | 249.9 s | 360.9 s | Real re-run log |
| Median token range (Sec 1) | "110–138" | "145–151" | Audited whitespace-token count |

## Structural corrections

- **MaxP (A6c) bug fixed**: short documents (no Colab chunks) now fall back to Dense256 score instead of being excluded from ranking.
- **Domain-macro convention**: all systems now use unweighted mean of 3 domain means everywhere (tables + text). Per-query differences only in significance table, labelled accordingly.
- **Script-generated prose**: all numbers in abstract, Sec 9.1, 9.3, 9.5 now read from CSVs via `numbers.tex` macros.
- **Audit notes**: A1 BM25/TF-IDF/LightGBM explanation cells rewritten to "cause not determined".
- **A7 test added**: paired significance test for A7 (Without Query Prefix) added to 14-test Holm family.
- **Table 4**: landscape layout, no font smaller than \footnotesize.
- **Evidence files**: real benchmark log, environment.txt, git_info.txt, latex_warnings.txt, pytest.txt added to 06_logs/.
- **Colab README**: prominent warning that executed notebook outputs are unavailable.
- **Long-doc analysis**: uses real bge-small tokenizer (AutoTokenizer, CPU, local_files_only=True); workplace-only analysis to avoid domain confound.
