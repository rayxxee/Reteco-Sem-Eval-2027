# A3 Ablation Study Notes (`Proposed-A3 Full`, 5 Seeds, 10k Paired Bootstrap CIs)

## Summary Table

| Ablation | Pool Recall | Macro nDCG@10 (± std) | $\Delta$ vs Full | 95% Bootstrap CI | Classification |
|---|---:|---:|---:|---:|---|
| Full Proposed-A3 (5 groups, Dense-512, Listwise) | 0.6253 | 0.3105 ± 0.0068 | +0.0000 | [+0.0000, +0.0000] | `reference` |
| - temporal (A2 year/recency) | 0.6253 | 0.3121 ± 0.0049 | +0.0016 | [-0.0083, +0.0117] | `within-noise` |
| - dense (bge-small scores/ranks) | 0.6253 | 0.3041 ± 0.0089 | -0.0063 | [-0.0289, +0.0122] | `within-noise` |
| - lexical (BM25/TFIDF/length) | 0.6253 | 0.3177 ± 0.0066 | +0.0073 | [-0.0145, +0.0307] | `negative` |
| - cross_encoder (MiniLM CE) | 0.6253 | 0.2447 ± 0.0129 | -0.0657 | [-0.1015, -0.0340] | `consistent` |
| - temporal_parse (regex+spaCy bounds) | 0.6253 | 0.3141 ± 0.0108 | +0.0037 | [-0.0054, +0.0120] | `within-noise` |
| - (temporal + dense) [2-way] | 0.6253 | 0.2929 ± 0.0068 | -0.0176 | [-0.0390, -0.0002] | `consistent` |
| - (lexical + dense) [2-way] | 0.6253 | 0.2808 ± 0.0073 | -0.0296 | [-0.0642, -0.0005] | `consistent` |
| Loss: Pointwise (L2 regression) | 0.6253 | 0.2950 ± 0.0099 | -0.0154 | [-0.0472, +0.0134] | `weak` |
| Pool: BM25-Clean@100 | 0.4263 | 0.2338 ± 0.0119 | -0.0766 | [-0.1514, -0.0194] | `consistent` |
| Pool: Clean-Union-512 (BM25+Dense) | 0.7177 | 0.2983 ± 0.0105 | -0.0122 | [-0.0310, +0.0047] | `weak` |
| Doc Length: 256 tokens (Dense-256) | 0.6548 | 0.3037 ± 0.0050 | -0.0068 | [-0.0263, +0.0112] | `weak` |
| Doc Length: MaxP (256w chunks) | 0.5361 | 0.3068 ± 0.0104 | -0.0037 | [-0.0314, +0.0208] | `within-noise` |

## Key Diagnostic Takeaways

1. **2-Way Interaction Analysis (`temporal x dense` and `lexical x dense`)**:
   - Individual drops: `-temporal` = `+0.0016`, `-dense` = `-0.0063`, sum = `-0.0047`; actual `-(temporal + dense)` = `-0.0176`.
   - Individual drops: `-lexical` = `+0.0073`, `-dense` = `-0.0063`, sum = `+0.0009`; actual `-(lexical + dense)` = `-0.0296`.
2. **Coverage vs. Ranking Separation**:
   - `BM25-Clean@100` caps gold recall at `0.4263` vs Dense-512 `0.6253`.
   - `Clean-Union-512` raises gold recall ceiling to `0.7177`, isolating ranking difficulty on BM25-only negatives.
3. **Hypothesis Outcomes per Ablation**:

- **- temporal (A2 year/recency)** (`within-noise`): Hypothesis: Raw year overlap/distance features aid chronological matching; removing them hurts temporal queries. Observed $\Delta$ = `+0.0016` (95% CI `[-0.0083, +0.0117]`, pool recall `0.6253`).
- **- dense (bge-small scores/ranks)** (`within-noise`): Hypothesis: Bi-encoder dense similarity provides coarse semantic calibration beyond CE/lexical features. Observed $\Delta$ = `-0.0063` (95% CI `[-0.0289, +0.0122]`, pool recall `0.6253`).
- **- lexical (BM25/TFIDF/length)** (`negative`): Hypothesis: Exact lexical overlap stabilizes technical/entity queries (especially quant) against dense drift. Observed $\Delta$ = `+0.0073` (95% CI `[-0.0145, +0.0307]`, pool recall `0.6253`).
- **- cross_encoder (MiniLM CE)** (`consistent`): Hypothesis: Cross-encoder fine-grained query-doc interaction is the single largest semantic accuracy driver. Observed $\Delta$ = `-0.0657` (95% CI `[-0.1015, -0.0340]`, pool recall `0.6253`).
- **- temporal_parse (regex+spaCy bounds)** (`within-noise`): Hypothesis: Parsed query year constraints help rank docs satisfying temporal intervals when constraints exist. Observed $\Delta$ = `+0.0037` (95% CI `[-0.0054, +0.0120]`, pool recall `0.6253`).
- **- (temporal + dense) [2-way]** (`consistent`): Hypothesis: Removing both temporal and dense tests whether their combined drop exceeds additive single-group effects. Observed $\Delta$ = `-0.0176` (95% CI `[-0.0390, -0.0002]`, pool recall `0.6253`).
- **- (lexical + dense) [2-way]** (`consistent`): Hypothesis: Removing both first-stage retrievers leaves only CE + temporal cues, testing cross-encoder self-sufficiency. Observed $\Delta$ = `-0.0296` (95% CI `[-0.0642, -0.0005]`, pool recall `0.6253`).
- **Loss: Pointwise (L2 regression)** (`weak`): Hypothesis: Listwise LambdaRank directly optimizes NDCG top ranks vs unweighted pointwise MSE over binary labels. Observed $\Delta$ = `-0.0154` (95% CI `[-0.0472, +0.0134]`, pool recall `0.6253`).
- **Pool: BM25-Clean@100** (`consistent`): Hypothesis: BM25-Clean pool limits gold recall vs Dense-512, testing coverage ceiling vs ranking quality. Observed $\Delta$ = `-0.0766` (95% CI `[-0.1514, -0.0194]`, pool recall `0.4263`).
- **Pool: Clean-Union-512 (BM25+Dense)** (`weak`): Hypothesis: Union pool increases gold recall ceiling (+0.0925) but injects lexical distractors that may dilute top-10. Observed $\Delta$ = `-0.0122` (95% CI `[-0.0310, +0.0047]`, pool recall `0.7177`).
- **Doc Length: 256 tokens (Dense-256)** (`weak`): Hypothesis: 256-token truncation misses late-article temporal/factual context needed in law and workplace. Observed $\Delta$ = `-0.0068` (95% CI `[-0.0263, +0.0112]`, pool recall `0.6548`).
- **Doc Length: MaxP (256w chunks)** (`within-noise`): Hypothesis: Passage-level MaxP recovers late-document evidence while preserving short-chunk precision. Observed $\Delta$ = `-0.0037` (95% CI `[-0.0314, +0.0208]`, pool recall `0.5361`).
