# Statistical Reliability Analysis — Assignment 3 (`n = 32` Dev Queries)

## Part 1: Observed Measurements

### 1.1 Paired Significance Tests (10,000 Sign-Flips, 10,000 Bootstrap Resamples, Holm-Bonferroni over 14 Pairs)

| System A | System B | $\Delta$ Macro | Pooled $\Delta$ | 95% Bootstrap CI | Cohen $d_z$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | W / T / L | MDE ($\alpha=.05$) | MDE (Holm) |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| Proposed-A3 Full (5-group LambdaRank) | Random Baseline | +0.3105 | +0.3166 | [+0.2011, +0.4371] | +0.908 | 0.00010 | 0.00140 | 19/13/0 | 0.1782 | 0.2468 |
| Proposed-A3 Full (5-group LambdaRank) | BM25-Raw (StarterKit, A2) | +0.2946 | +0.3002 | [+0.1922, +0.4136] | +0.908 | 0.00010 | 0.00140 | 19/13/0 | 0.1691 | 0.2342 |
| Proposed-A3 Full (5-group LambdaRank) | BM25-Clean (noHTML+SW) | +0.1728 | +0.1775 | [+0.1010, +0.2648] | +0.726 | 0.00010 | 0.00140 | 18/14/0 | 0.1251 | 0.1732 |
| Proposed-A3 Full (5-group LambdaRank) | TF-IDF | +0.1631 | +0.1683 | [+0.0783, +0.2667] | +0.601 | 0.00080 | 0.00720 | 14/13/5 | 0.1431 | 0.1983 |
| Proposed-A3 Full (5-group LambdaRank) | Classical LGBM (BM25-Clean@50) | +0.2052 | +0.2087 | [+0.1192, +0.3065] | +0.750 | 0.00010 | 0.00140 | 17/13/2 | 0.1423 | 0.1970 |
| Proposed-A3 Full (5-group LambdaRank) | RRF-Clean512 (BM25-Clean + Dense-512) | +0.0815 | +0.0836 | [+0.0347, +0.1418] | +0.525 | 0.00130 | 0.01040 | 13/14/5 | 0.0815 | 0.1128 |
| Proposed-A3 Full (5-group LambdaRank) | A2 Proposed-256 (LambdaRank) | +0.1230 | +0.1249 | [+0.0736, +0.1792] | +0.797 | 0.00010 | 0.00140 | 16/14/2 | 0.0802 | 0.1110 |
| Proposed-A3 Full (5-group LambdaRank) | A2 Proposed-512 (LambdaRank) | +0.0987 | +0.1002 | [+0.0449, +0.1594] | +0.593 | 0.00150 | 0.01050 | 15/12/5 | 0.0865 | 0.1197 |
| Proposed-A3 Full (5-group LambdaRank) | Frozen Dense-256 (bge-small) | +0.0673 | +0.0687 | [+0.0020, +0.1399] | +0.339 | 0.06309 | 0.31547 | 11/15/6 | 0.1039 | 0.1439 |
| Proposed-A3 Full (5-group LambdaRank) | Frozen Dense-512 (bge-small) | +0.0394 | +0.0399 | [-0.0169, +0.0993] | +0.232 | 0.20098 | 0.80392 | 11/15/6 | 0.0879 | 0.1218 |
| Proposed-A3 Full (5-group LambdaRank) | CE (MiniLM-L-6-v2) top-20 | +0.0072 | +0.0075 | [-0.0326, +0.0462] | +0.065 | 0.73053 | 1.00000 | 10/15/7 | 0.0590 | 0.0818 |
| Proposed-A3 Full (5-group LambdaRank) | Fine-Tuned BGE (Temporal Hard Negs) | +0.0046 | +0.0044 | [-0.0425, +0.0509] | +0.032 | 0.85511 | 1.00000 | 10/14/8 | 0.0707 | 0.0979 |
| Fine-Tuned BGE (Temporal Hard Negs) | Frozen Dense-512 (bge-small) | +0.0348 | +0.0355 | [+0.0083, +0.0693] | +0.396 | 0.02450 | 0.14699 | 9/20/3 | 0.0458 | 0.0635 |
| CE (MiniLM-L-6-v2) top-20 | Frozen Dense-512 (bge-small) | +0.0321 | +0.0324 | [-0.0139, +0.0856] | +0.221 | 0.22458 | 0.80392 | 9/18/5 | 0.0749 | 0.1038 |

### 1.2 Seed-Level Stability (`Proposed-A3 Full` Seeds 42–46 vs `Frozen Dense-512`)

| Seed | Macro nDCG@10 | $\Delta$ vs Dense-512 | Paired $p_{\text{raw}}$ | W / T / L |
|---:|---:|---:|---:|:---:|
| 42 | 0.3080 | +0.0369 | 0.18058 | 12/15/5 |
| 43 | 0.3190 | +0.0479 | 0.20278 | 11/15/6 |
| 44 | 0.3031 | +0.0320 | 0.30817 | 9/16/7 |
| 45 | 0.3180 | +0.0469 | 0.14569 | 12/16/4 |
| 46 | 0.3041 | +0.0330 | 0.35326 | 9/17/6 |

### 1.3 Domain Breakdown (`Proposed-A3 Full` vs Strong Baselines)

| Domain ($n$) | Proposed-A3 Full | Frozen Dense-512 | $\Delta$ vs Dense-512 | CE MiniLM top-20 | FT BGE Hard Neg |
|---|---:|---:|---:|---:|---:|
| quant (10) | 0.1147 | 0.0924 | +0.0223 | 0.1168 | 0.1046 |
| law (11) | 0.3930 | 0.3634 | +0.0296 | 0.3751 | 0.3781 |
| workplace (11) | 0.4237 | 0.3575 | +0.0662 | 0.4178 | 0.4349 |

### 1.4 Cross-Metric Consistency & System Ranking Agreement (Kendall's $\tau$ over 27 Systems)

| Metric | Proposed-A3 Full | Frozen Dense-512 | Domain-Macro $\Delta$ | Paired $p_{\text{raw}}$ |
|---|---:|---:|---:|---:|
| `ndcg_cut_10` | 0.3105 | 0.2711 | +0.0394 | 0.20098 |
| `recall_10` | 0.3767 | 0.3740 | +0.0027 | 0.95610 |
| `map_cut_10` | 0.2426 | 0.1930 | +0.0496 | 0.11299 |
| `recip_rank` | 0.3633 | 0.3102 | +0.0531 | 0.13719 |

Kendall's $\tau$ matrix across all 27 evaluated systems:

| Metric | ndcg_cut_10 | recall_10 | map_cut_10 | recip_rank |
|---|---:|---:|---:|---:|
| `ndcg_cut_10` | 1.0000 | 0.8331 | 0.9202 | 0.8689 |
| `recall_10` | 0.8331 | 1.0000 | 0.7532 | 0.7361 |
| `map_cut_10` | 0.9202 | 0.7532 | 1.0000 | 0.8575 |
| `recip_rank` | 0.8689 | 0.7361 | 0.8575 | 1.0000 |

## Part 2: Plain-Language Interpretation & Statistical Limitations

1. **Which improvements are statistically solid at $n=32$**: Out of 12 primary comparisons against `Proposed-A3 Full`, **8** remain significant at $p_{\text{Holm}} < 0.05$ after Holm-Bonferroni correction across 14 tests.
2. **Statistical power ceiling at $n=32$**: Against `Frozen Dense-512`, `Proposed-A3 Full` achieves a positive domain-macro gain of `+0.0394` (`W/T/L = 11/15/6`, every single seed 42–46 outperforms Dense-512 cleanly by `+0.032` to `+0.049`, and wins on all 3 domains). However, per-query score variance (`sd_diff = 0.1719`) sets the 80%-power Minimum Detectable Effect at `0.0879` uncorrected (`0.1218` after Holm correction). Therefore, a `~+0.039` gain over Dense-512 has raw $p = 0.20098$, which does not survive strict 14-way Holm correction without more queries.
3. **Fine-tuned and Cross-Encoder vs Proposed-A3 Full**: Differences among the top three neural systems (`Proposed-A3 Full` `0.3105`, `Fine-Tuned BGE` `0.3059`, `CE MiniLM top-20` `0.3032`) are well below the MDE (`~0.09`), meaning dev alone cannot establish a statistically significant ordering among these top three — selection relies on strict Train-CV plus directional agreement across seeds, domains, and multiple IR metrics.
4. **Cross-metric ranking stability**: Across all 27 systems, Kendall's $\tau$ between `ndcg_cut_10` and `map_cut_10` (`0.9202`), `recip_rank` (`0.8689`), and `recall_10` (`0.8331`) shows high rank-order agreement regardless of evaluation metric.
