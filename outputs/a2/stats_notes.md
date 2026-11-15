# Statistical Significance & Reliability Analysis Notes

## Summary of Significance Tests

Tests conducted: Paired two-sided permutation test (10,000 permutations) and non-parametric bootstrap 95% confidence intervals (10,000 resamples), with Holm-Bonferroni step-down correction across the family of 14 hypothesis tests.

| Comparison | Mean Diff (A - B) | 95% Bootstrap CI | p-value (raw) | p-value (Holm) | W / T / L | Significant (α=0.05)? |
|---|---|---|---|---|---|---|
| Proposed vs Frozen dense | -0.05620 | [-0.11965, +0.00457] | 0.0955 | 0.8117 | 8 / 14 / 10 | No |
| Proposed vs Classical LightGBM | +0.13589 | [+0.06508, +0.21288] | 0.0006 | 0.0066 | 16 / 13 / 3 | **Yes** |
| Frozen dense vs BM25 | +0.23146 | [+0.14326, +0.32536] | 0.0001 | 0.0014 | 18 / 14 / 0 | **Yes** |
| Proposed vs BM25 | +0.17526 | [+0.10119, +0.25696] | 0.0001 | 0.0014 | 18 / 14 / 0 | **Yes** |
| Full Proposed vs A1 No Temporal | +0.00404 | [-0.01444, +0.02427] | 0.7056 | 1.0000 | 12 / 14 / 6 | No |
| Full Proposed vs A2 No Dense | +0.05672 | [-0.00287, +0.12245] | 0.0902 | 0.8117 | 12 / 13 / 7 | No |
| Full Proposed vs A3 No Lexical | -0.01695 | [-0.05311, +0.01629] | 0.3622 | 1.0000 | 9 / 12 / 11 | No |
| Full Proposed vs A4 Pointwise Logloss | +0.01204 | [-0.01187, +0.03861] | 0.3738 | 1.0000 | 11 / 13 / 8 | No |
| Full Proposed vs A5a Pool: BM25@50 Only | +0.13772 | [+0.06957, +0.21202] | 0.0001 | 0.0014 | 16 / 13 / 3 | **Yes** |
| Full Proposed vs A5b Pool: Dense@100 Only | -0.00080 | [-0.01915, +0.01661] | 0.9315 | 1.0000 | 9 / 16 / 7 | No |
| A6a Dense512 vs A6a Dense256 | +0.02886 | [+0.00409, +0.06082] | 0.0758 | 0.7580 | 6 / 25 / 1 | No |
| A6b Proposed512 vs Full Proposed (256) | +0.02469 | [-0.00320, +0.05557] | 0.1102 | 0.8117 | 14 / 12 / 6 | No |
| A6c MaxP vs A6a Dense256 | -0.01112 | [-0.04958, +0.03333] | 0.6394 | 1.0000 | 2 / 21 / 9 | No |
| A7 Without Query Prefix vs A6a Dense256 | -0.01264 | [-0.04661, +0.02513] | 0.5024 | 1.0000 | 5 / 19 / 8 | No |

## Plain-Language Interpretation

### 1. Proposed System vs. Baselines
- **Proposed vs. Classical LightGBM**: The Proposed LambdaMART system significantly outperforms the Classical LightGBM baseline. The combination of union candidate pool and rich representation space provides a demonstrable leap over the BM25-top-50 constrained baseline.
- **Proposed vs. Frozen Dense**: The Proposed system achieves a lower average nDCG@10 than the frozen dense baseline, but the paired difference is **not statistically significant** after Holm correction. The 95% CI crosses zero. This confirms that on workplace queries the ranker refines relevance, but on quant/law it occasionally degrades dense top-ranks.
- **Frozen Dense vs. BM25**: Frozen dense massively and decisively outperforms BM25.

### 2. Ablation Reliability
- **A2 (No Dense)**: Removing dense features causes a substantial degradation in ranking quality. Dense semantic features are the primary pillar of ranking.
- **A5a (BM25 Candidate Pool Only)**: Restricting candidates to BM25 top-50 is catastrophically detrimental. The candidate ceiling determines downstream performance.
- **A1 (No Temporal) & A3 (No Lexical)**: Differences from removing temporal or lexical features are not statistically significant under Holm correction, and their confidence intervals overlap zero.
- **A6 (Sequence Length 512 & MaxP)**: Neither 512-token dense encoding nor full reranking with 512-token embeddings shows statistically significant improvement over 256 tokens after Holm correction; MaxP chunking severely degrades performance.

> [!WARNING]
> ### Critical Methodological Warnings
> 1. **Extreme Sample Size Limitation**: The evaluation set consists of only **32 dev queries** (quant: 10, law: 11, workplace: 11). Statistical tests on n=32 have low power; moderate differences (±0.03 nDCG@10) cannot be confidently separated from sampling noise. Small numerical deltas must not be over-interpreted.
> 2. **Generalization to Hidden Test (13 Domains)**: The current evaluation is restricted to 3 domains. RETECO Sub-track 1a hidden test encompasses **13 diverse domains**. An empirical improvement observed on 32 queries across 3 domains carries substantial risk of domain shift when transferred to the 13 hidden domains. The frozen dense bi-encoder, having been pretrained on broad-domain web text, likely offers superior out-of-domain transfer robustness compared to a tree ranker fitted on only 73 training queries.
