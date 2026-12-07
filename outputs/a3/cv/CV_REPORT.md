# Checkpoint 2: corrected train-CV (references + C1–C3)

Train data only (73 queries, frozen folds `data/splits/train_cv_folds.csv`). Each held-out fold is scored against the full official train qrels, domain-macro nDCG@10; mean, **sample SD** and **SE = SD/√5** over the 5 folds. Model seed 42 for the grids. No dev data was read. Per-domain columns: per-domain CV = mean over folds of within-fold domain means (they average exactly to the CV column).

## Summary (best configuration per candidate)

| System | Provenance | CV nDCG@10 | SD | SE | quant | law | workplace | Config |
|---|---|---|---|---|---|---|---|---|
| C3 (dense/S5 interpolation) | A3 (this work) | 0.2461 | 0.0653 | 0.0292 | 0.1684 | 0.2222 | 0.3476 | `{"n_estimators": 100, "num_leaves": 31, "max_negatives": "50", "alpha": 0.3}` |
| C2 (dense init_score) | A3 (this work) | 0.2382 | 0.0482 | 0.0216 | 0.1554 | 0.2471 | 0.3120 | `{"n_estimators": 50, "num_leaves": 15, "max_negatives": "25", "init_lambda": 5.0}` |
| ref:dense256 | A1 frozen bge-small-en-v1.5, 256 tokens (saved run) | 0.2261 | 0.0728 | 0.0326 | 0.1623 | 0.2322 | 0.2838 | `` |
| C1 (S5 grid) | A3 (this work) | 0.2252 | 0.0852 | 0.0381 | 0.1107 | 0.2212 | 0.3436 | `{"n_estimators": 50, "num_leaves": 7, "max_negatives": "all"}` |
| ref:dense512 | Prior-team-A3 (re-scored); not regenerable locally | 0.2087 | 0.0449 | 0.0201 | 0.1521 | 0.2338 | 0.2403 | `` |
| ref:bm25_clean | Prior-team-A3 (re-scored) | 0.1758 | 0.0472 | 0.0211 | 0.0957 | 0.1837 | 0.2479 | `` |
| ref:tfidf | A1 corpus TF-IDF cosine (saved run) | 0.1569 | 0.0695 | 0.0311 | 0.1754 | 0.1971 | 0.0983 | `` |
| ref:bm25 | starter-kit BM25 k1=0.9 b=0.4 (saved run) | 0.0337 | 0.0319 | 0.0143 | 0.0000 | 0.0378 | 0.0633 | `` |

## Seed sensitivity of each candidate's best config (seeds 42–46, same folds)

| Candidate | mean CV over seeds | sample SD over 5 seeds | min | max |
|---|---|---|---|---|
| C1 | 0.2049 | 0.0141 | 0.1873 | 0.2252 |
| C2 | 0.2238 | 0.0155 | 0.1980 | 0.2382 |
| C3 | 0.2295 | 0.0162 | 0.2044 | 0.2461 |

## Tie rule preview (A3_HYBRID_PLAN §3; NOT the frozen selection)

Best: **C3 (dense/S5 interpolation)** (0.2461, SE 0.0292). Candidates within 1 SE: C1 (S5 grid), C2 (dense init_score), C3 (dense/S5 interpolation). Simplest within 1 SE: **C1 (S5 grid)**. C4/C5 (cross-encoder) are not yet evaluated, so no selection is made here.

## A2 grid: old (pool-only qrels, query mean, no-gold queries dropped) vs corrected

| n_est | leaves | A2 reported | old (recomputed) | corrected | SE | rank old→corr | old − dense(old 0.3003) | corrected − dense (0.2261) |
|---|---|---|---|---|---|---|---|---|
| 50 | 15 | 0.3008 | 0.3008 | 0.2209 | 0.0248 | 3→1 | +0.0005 | -0.0052 |
| 50 | 31 | 0.3026 | 0.3026 | 0.2185 | 0.0256 | 1→2 | +0.0022 | -0.0076 |
| 200 | 31 | 0.3019 | 0.3019 | 0.2174 | 0.0201 | 2→3 | +0.0015 | -0.0087 |
| 100 | 31 | 0.2990 | 0.2990 | 0.2168 | 0.0244 | 4→4 | -0.0013 | -0.0093 |
| 400 | 31 | 0.2976 | 0.2976 | 0.2161 | 0.0212 | 5→5 | -0.0027 | -0.0100 |
| 50 | 7 | 0.2900 | 0.2900 | 0.2128 | 0.0266 | 6→6 | -0.0104 | -0.0133 |
| 100 | 15 | 0.2878 | 0.2878 | 0.2095 | 0.0265 | 8→7 | -0.0126 | -0.0166 |
| 200 | 15 | 0.2890 | 0.2890 | 0.2089 | 0.0205 | 7→8 | -0.0113 | -0.0172 |
| 100 | 7 | 0.2806 | 0.2806 | 0.2066 | 0.0293 | 9→9 | -0.0197 | -0.0195 |
| 400 | 7 | 0.2755 | 0.2755 | 0.1963 | 0.0215 | 10→10 | -0.0248 | -0.0298 |
| 400 | 15 | 0.2670 | 0.2670 | 0.1957 | 0.0224 | 11→11 | -0.0333 | -0.0304 |
| 200 | 7 | 0.2623 | 0.2623 | 0.1889 | 0.0177 | 12→12 | -0.0380 | -0.0372 |

Configurations beating dense: **3/12 under the old scoring, 0/12 corrected.** Max |old recomputed − A2 reported| = 1.11e-16.
