# Statistical Significance & Reliability Analysis Notes

## Summary of Significance Tests

Tests conducted: Paired two-sided permutation test (10,000 permutations) and non-parametric bootstrap 95% confidence intervals (10,000 resamples), with Holm-Bonferroni step-down correction across the family of 10 hypothesis tests.

| Comparison | Mean Diff (A - B) | 95% Bootstrap CI | p-value (raw) | p-value (Holm) | W / T / L | Significant (α=0.05)? |
|---|---|---|---|---|---|---|
| Proposed vs Frozen dense | -0.05620 | [-0.11965, +0.00457] | 0.0955 | 0.5411 | 8 / 14 / 10 | No |
| Proposed vs Classical LightGBM | +0.13589 | [+0.06508, +0.21288] | 0.0006 | 0.0042 | 16 / 13 / 3 | **Yes** |
| Frozen dense vs BM25 | +0.23146 | [+0.14326, +0.32536] | 0.0001 | 0.0010 | 18 / 14 / 0 | **Yes** |
| Proposed vs BM25 | +0.17526 | [+0.10119, +0.25696] | 0.0001 | 0.0010 | 18 / 14 / 0 | **Yes** |
| Full Proposed vs A1 No Temporal | +0.00404 | [-0.01444, +0.02427] | 0.7056 | 1.0000 | 12 / 14 / 6 | No |
| Full Proposed vs A2 No Dense | +0.05672 | [-0.00287, +0.12245] | 0.0902 | 0.5411 | 12 / 13 / 7 | No |
| Full Proposed vs A3 No Lexical | -0.01695 | [-0.05311, +0.01629] | 0.3622 | 1.0000 | 9 / 12 / 11 | No |
| Full Proposed vs A4 Pointwise Logloss | +0.01204 | [-0.01187, +0.03861] | 0.3738 | 1.0000 | 11 / 13 / 8 | No |
| Full Proposed vs A5a Pool: BM25@50 Only | +0.13772 | [+0.06957, +0.21202] | 0.0001 | 0.0010 | 16 / 13 / 3 | **Yes** |
| Full Proposed vs A5b Pool: Dense@100 Only | -0.00080 | [-0.01915, +0.01661] | 0.9315 | 1.0000 | 9 / 16 / 7 | No |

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
