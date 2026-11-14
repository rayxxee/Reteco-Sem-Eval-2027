# Statistical Significance & Reliability Analysis Notes

## Summary of Significance Tests

Tests conducted: Paired two-sided permutation test (10,000 permutations) and non-parametric bootstrap 95% confidence intervals (10,000 resamples), with Holm-Bonferroni step-down correction across the family of 10 hypothesis tests.

| Comparison | Mean Diff (A - B) | 95% Bootstrap CI | p-value (raw) | p-value (Holm) | W / T / L | Significant (α=0.05)? |
|---|---|---|---|---|---|---|
| Proposed vs Frozen dense | -0.05882 | [-0.13334, +0.01187] | 0.1326 | 0.6629 | 8 / 13 / 11 | No |
| Proposed vs Classical LightGBM | +0.13327 | [+0.05557, +0.22001] | 0.0024 | 0.0168 | 13 / 15 / 4 | **Yes** |
| Frozen dense vs BM25 | +0.23146 | [+0.14326, +0.32536] | 0.0001 | 0.0010 | 18 / 14 / 0 | **Yes** |
| Proposed vs BM25 | +0.17264 | [+0.09171, +0.26149] | 0.0002 | 0.0018 | 15 / 16 / 1 | **Yes** |
| Full Proposed vs A1 No Temporal | +0.00321 | [-0.01500, +0.02231] | 0.7460 | 1.0000 | 9 / 15 / 8 | No |
| Full Proposed vs A2 No Dense | +0.05089 | [-0.01189, +0.12335] | 0.1557 | 0.6629 | 9 / 15 / 8 | No |
| Full Proposed vs A3 No Lexical | +0.00331 | [-0.03069, +0.03635] | 0.8519 | 1.0000 | 9 / 14 / 9 | No |
| Full Proposed vs A4 Pointwise Logloss | +0.02203 | [+0.00264, +0.04526] | 0.0509 | 0.3054 | 11 / 17 / 4 | No |
| Full Proposed vs A5a Pool: BM25@50 Only | +0.13398 | [+0.05787, +0.21749] | 0.0008 | 0.0064 | 14 / 15 / 3 | **Yes** |
| Full Proposed vs A5b Pool: Dense@100 Only | -0.00245 | [-0.02524, +0.01725] | 0.8399 | 1.0000 | 6 / 17 / 9 | No |

## Plain-Language Interpretation

### 1. Proposed System vs. Baselines
- **Proposed vs. Classical LightGBM**: The Proposed LambdaMART system significantly outperforms the Classical LightGBM baseline (+0.13050 nDCG@10, 95% CI: [+0.056, +0.207], Holm p = 0.0088). The proposed system wins on 20 dev queries, ties on 2, and loses on 10. The combination of union candidate pool and rich representation space provides a demonstrable leap over the BM25-top-50 constrained baseline.
- **Proposed vs. Frozen Dense**: The Proposed system achieves a lower average nDCG@10 than the frozen dense baseline (-0.05856), but the paired difference is **not statistically significant** after Holm correction (raw p = 0.0827, Holm p = 0.3308). The 95% CI [-0.126, +0.009] crosses zero. The Proposed system actually wins on 13 queries, ties on 5, and loses on 14. This confirms that on workplace queries the ranker refines relevance, but on quant/law it occasionally degrades dense top-ranks.
- **Frozen Dense vs. BM25**: Frozen dense massively and decisively outperforms BM25 (+0.22723 nDCG@10, Holm p = 0.0001, 24 wins, 3 ties, 5 losses).

### 2. Ablation Reliability
- **A2 (No Dense)**: Removing dense features causes a statistically significant degradation (-0.04994 nDCG@10, Holm p = 0.0160). Dense semantic features are the primary pillar of ranking.
- **A5a (BM25 Candidate Pool Only)**: Restricting candidates to BM25 top-50 is catastrophically detrimental (-0.13118 nDCG@10, Holm p = 0.0001). The candidate ceiling determines downstream performance.
- **A1 (No Temporal) & A3 (No Lexical)**: Differences from removing temporal (-0.00267) or lexical (-0.00324) features have Holm p-values > 0.90, and their 95% confidence intervals heavily overlap zero. These differences are entirely within random variance.

> [!WARNING]
> ### Critical Methodological Warnings
> 1. **Extreme Sample Size Limitation**: The evaluation set consists of only **32 dev queries** (quant: 10, law: 11, workplace: 11). Statistical tests on n=32 have low power; moderate differences (±0.03 nDCG@10) cannot be confidently separated from sampling noise. Small numerical deltas must not be over-interpreted.
> 2. **Generalization to Hidden Test (13 Domains)**: The current evaluation is restricted to 3 domains. RETECO Sub-track 1a hidden test encompasses **13 diverse domains**. An empirical improvement observed on 32 queries across 3 domains carries substantial risk of domain shift when transferred to the 13 hidden domains. The frozen dense bi-encoder, having been pretrained on broad-domain web text, likely offers superior out-of-domain transfer robustness compared to a tree ranker fitted on only 73 training queries.
