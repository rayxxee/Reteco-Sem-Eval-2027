# Diagnosis: Why Proposed-A2 Scored Below Frozen Dense-512

## 1. Feature Importance Audit (`outputs/a2/tables/proposed_feature_importances.csv`)

Top 10 features by LambdaRank gain share in A2:

| Feature | Gain | Gain Share (%) | Avg Splits |
|---|---:|---:|---:|
| `dense_score_norm` | 2075.0 | 33.2% | 190.0 |
| `dense_rank` | 761.1 | 12.2% | 112.6 |
| `tfidf_cosine` | 545.2 | 8.7% | 195.8 |
| `len_doc` | 518.1 | 8.3% | 156.0 |
| `jaccard_overlap` | 421.5 | 6.8% | 154.8 |
| `len_ratio` | 323.1 | 5.2% | 116.6 |
| `rank_fusion` | 302.4 | 4.8% | 95.8 |
| `dense_score` | 299.5 | 4.8% | 127.0 |
| `bm25_norm` | 290.7 | 4.7% | 109.6 |
| `bm25_score` | 194.8 | 3.1% | 78.8 |

- Length features (`len_doc`, `len_ratio`, `len_query`, `log_len_doc`) absorb **16.6%** of total tree split gain.
- Noisy raw-BM25 features (`bm25_norm`, `bm25_score`, `bm25_rank`, `reciprocal_rank`) absorb **9.1%** of total gain despite A2 raw BM25 achieving only `0.0159` nDCG@10.
- With only **73 train queries** and weak regularization (`num_leaves=31`, `min_child_samples=5`), unconstrained LambdaRank trees overwrite the calibrated `bge-small` cosine ordering with high-variance splits on document length, TF-IDF, and noisy raw BM25.

## 2. Per-Query Deltas (`A6b Proposed-512` minus `Frozen Dense-512` on Dev)

- **Win / Tie / Loss**: `10 / 11 / 11` across 32 dev queries.
- **Domain mean drops**: `law` `-0.1207`, `workplace` `-0.0309`, `quant` `-0.0263`.

Worst 8 per-query regressions:

| Domain | Query ID | Frozen Dense-512 | A6b Proposed-512 | Delta |
|---|---|---:|---:|---:|
| law | `104892_830` | 0.6309 | 0.0000 | -0.6309 |
| law | `103790_832` | 1.0000 | 0.5347 | -0.4653 |
| law | `102997_839` | 0.6367 | 0.3106 | -0.3261 |
| workplace | `200148_1194` | 0.3155 | 0.0000 | -0.3155 |
| workplace | `191906_1200` | 0.6257 | 0.3229 | -0.3028 |
| quant | `73356_1084` | 0.6131 | 0.3930 | -0.2202 |
| quant | `70819_1086` | 0.1934 | 0.0000 | -0.1934 |
| law | `106440_824` | 0.4218 | 0.3279 | -0.0939 |

## 3. Pool Recall Ceiling Comparison (Dev Macro)

- `Dense-512@100` dev recall: **0.6252** (all candidates already have reliable dense similarity).
- `Clean-Union-512` (`BM25-Clean@100 ∪ Dense-512@100`) dev recall: **0.7177** (+`0.0925` ceiling gain, but introduces BM25-only negatives that require careful calibration).
