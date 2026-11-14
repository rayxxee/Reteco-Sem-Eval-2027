# Ablation Study & Subgroup Analysis Notes

## Key Findings

1. **A2 No Dense is catastrophic**:
   - Macro nDCG@10 drops from **0.18749** to **0.13178** (delta: **-0.05571**).
   - Confirms hypothesis: dense representation is the primary driver of ranking quality.

2. **A1 Temporal Features Impact**:
   - Removing all 11 temporal features changes macro nDCG@10 from **0.18749** to **0.18358** (delta: **-0.00391**).
   - **Crucial statistical note**: The delta is well within the 1-standard-deviation error bar (±0.01378). In accordance with scientific rigor, this difference cannot be interpreted as a statistically verified degradation.

3. **A4 Pointwise vs LambdaRank**:
   - Pointwise binary logloss scores **0.17543** vs LambdaRank **0.18749**.
   - Pairwise listwise optimization shows a moderate advantage for top-10 ranking cutoffs.

4. **A5 Candidate Pool Ceiling**:
   - BM25-only top-50 candidate pool yields **0.05228**.
   - Dense-only top-100 pool yields **0.18808**.
   - Union pool provides higher candidate gold recall ceiling (67.37% macro-dev).

5. **Do Aggregate Scores Hide Weaknesses? (Subgroup Analysis)**:
   - **Domain disparity is acute**: Workplace scores **0.31990**, Law scores **0.19212**, while Quant achieves only **0.04162**. The macro average (0.18455) masks the near-total failure of the reranker on mathematical/financial temporal logic in the Quant domain.
   - **Year presence**: Queries with explicit 4-digit years achieve higher ranking accuracy than queries with implicit/relative temporal phrasing.
   - **Gold document density**: Queries with 3+ gold documents have higher nDCG@10 than single-gold queries due to higher positive hit probability in top ranks.
