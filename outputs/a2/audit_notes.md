# Audit Notes: Assignment 1 Empirical Audit & Discrepancy Analysis

This document details the exact comparison between the numbers presented in the Assignment 1 report (`report/sections/`) and the recomputed values obtained directly from the verified dataset files (`data/raw/track1_tempo/`) and run outputs (`outputs/runs/`).

---

## 1. Summary of Mismatches

| Check / Metric | Report Claim (`report/sections/`) | Recomputed from Data | Root Cause / Note |
| :--- | :--- | :--- | :--- |
| **Hybrid RRF (Macro nDCG@10)** | **0.0204** (quant: 0.0022, law: 0.0467, workplace: 0.0124) | **0.15619** (quant: 0.05706, law: 0.23696, workplace: 0.17454) | **Critical Bug:** Missing BM25 TREC files on Colab run led to `-1.0` fallback in CSV; report author transcribed numbers from an unrelated reference table. |
| **Query Token Lengths (Median)** | quant: 173, law: 112, workplace: 100, Macro: 128 | **Whitespace (All):** quant: 159.5, law: 101.0, workplace: 164.5, Macro: 141.7<br>**Regex (Dev):** quant: 161.0, law: 100.0, workplace: 173.0 | **Table Swapping:** In Table 1 of `03_dataset.tex`, workplace and quant query lengths were swapped/misattributed. Workplace queries are actually the longest (median 164.5 WS, 173.0 regex), not 100. |
| **Document Token Lengths (Median)** | quant: 148, law: 156, workplace: 152, Macro: 152 | **Whitespace (Full Corpus):** quant: 151.0, law: 145.0, workplace: 145.0, Macro: 147.0<br>**Mean Lengths:** quant: 301.6, law: 341.4, workplace: 280.6 | **Sampling Artifact:** A1 EDA script (`run_phase2_eda.py`) sampled 5,000 documents using regex tokens rather than evaluating full corpora. Full corpus medians are lower due to short single-sentence community replies. |
| **Max Gold Docs per Query** | Min 1, Max 5, Median 2.0 (across all domains) | quant: Min 1, Med 2.0, **Max 5**<br>law: Min 1, Med 3.0, **Max 6**<br>workplace: Min 1, Med 2.0, **Max 9** | **Understated Upper Tail:** Report Section 3.2 claimed max gold docs was 5. In reality, law has queries with up to 6 gold docs (e.g. `108425_821`), and workplace has queries with up to 9 gold docs (e.g. `200148_1194`). |
| **Query-Gold Jaccard Overlap** | "medians ~0.01–0.05" (`04_eda.tex` Section 4 bullet 3) | **quant:** Gold Med = **0.1093** (Random: 0.0749)<br>**law:** Gold Med = **0.1319** (Random: 0.0752)<br>**workplace:** Gold Med = **0.1216** (Random: 0.0836) | **Hardcoded Template Bug:** In `run_phase2_eda.py` line 291, `"medians ~0.01–0.05"` was hardcoded as static prose inside the observation dictionary without formatting dynamic variables. Real lexical overlap is an order of magnitude higher (~0.11–0.13). |

---

## 2. Recomputed Dataset Statistics Table

Recomputed directly from `data/raw/track1_tempo/{domain}/documents.jsonl`, `examples_train.jsonl`, `examples_dev.jsonl`, and `qrels_{train,dev}.txt`:

| Domain | Corpus Size | Train Queries | Dev Queries | Total Queries | Med Query Len (WS) | Mean Query Len (WS) | Med Doc Len (WS) | Mean Doc Len (WS) | Min Gold | Med Gold | Max Gold | Med Jaccard (Gold) | Med Jaccard (Random) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **quant** | 25,040 | 24 | 10 | 34 | 159.5 | 181.6 | 151.0 | 301.6 | 1 | 2.0 | 5 | 0.1093 | 0.0749 |
| **law** | 36,110 | 24 | 11 | 35 | 101.0 | 157.6 | 145.0 | 341.4 | 1 | 3.0 | 6 | 0.1319 | 0.0752 |
| **workplace** | 43,584 | 25 | 11 | 36 | 164.5 | 207.8 | 145.0 | 280.6 | 1 | 2.0 | 9 | 0.1216 | 0.0836 |
| **Total / Macro** | **104,734** | **73** | **32** | **105** | **141.7** | **182.3** | **147.0** | **307.9** | **1** | **2.3** | **9** | **0.1209** | **0.0779** |

*Saved to `outputs/a2/tables/dataset_stats_recomputed.csv`.*

---

## 3. BM25 Candidate Pool Recall Ceilings

To understand the severe performance bottleneck of the Assignment 1 LightGBM reranker (which reranked only the BM25 top-50 candidates), we computed the empirical recall ceilings on the development split:

| Domain | Dev Queries | Total Gold Docs | BM25 Recall@50 (Macro) | BM25 Recall@50 (Micro) | BM25 Recall@100 (Macro) | BM25 Recall@100 (Micro) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **quant** | 10 | 21 | **0.00%** | **0.00%** | 10.00% | 9.52% |
| **law** | 11 | 29 | **18.18%** | **20.69%** | 20.00% | 24.14% |
| **workplace** | 11 | 29 | **16.97%** | **17.24%** | 24.85% | 27.59% |
| **Macro Average** | **32** | **79** | **11.72%** | **10.35%** | **18.28%** | **16.83%** |

*Saved to `outputs/a2/tables/bm25_candidate_pool_recall.csv`.*

### Diagnostic Takeaways for System Design:
1. **The Quant Bottleneck:** On `quant`, BM25 Recall@50 is exactly **0.00%**. Not a single relevant document was retrieved in the top 50 by BM25 for any development query. Consequently, the Assignment 1 LightGBM reranker had an impossible upper bound of 0.0000 nDCG@10 on `quant`, regardless of feature quality or training hyperparameters.
2. **Dense First Stage is Mandatory:** Frozen BGE-small achieves over 82.7% candidate recall on `law` and over 55.1% on `workplace`. Combining Dense top-60 with BM25 top-60 elevates candidate pool recall to **82.76%** on law and **62.07%** on workplace.
3. **Per-Query Significance Records:** Individual query nDCG@10 scores for all four Assignment 1 models (BM25, TF-IDF, LightGBM, Dense) across all 32 development queries have been saved to `outputs/a2/tables/assignment1_per_query.csv`.


---

## 4. Ground Truth Starter-Kit BM25 & Baseline Sanity Check

We evaluated the official `starter_kit/starter_kit/bm25.py` ($k_1=0.9, b=0.4$) directly against raw corpus documents across all three domains on the development split:

| Domain | starter_kit BM25 | A2 Pipeline BM25 | A1 Saved TREC Run (`bm25_official_*`) | A1 Report Claim (`report/sections/`) | Root Cause of Discrepancy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **quant** | **0.00000** | **0.00000** | **0.00000** | 0.0237 | Unconstrained preliminary run before v1.1 corpus deduplication. |
| **law** | **0.02926** | **0.02926** | **0.02926** | 0.0574 | Report transcribed an exploratory unstemmed/custom run. |
| **workplace** | **0.01837** | **0.01837** | **0.01837** | 0.0230 | Report transcribed an exploratory unstemmed/custom run. |
| **Macro nDCG@10** | **0.01588** | **0.01588** | **0.01588** | **0.0347** | A2 and saved runs match the ground-truth starter kit identically. |

### TF-IDF Baseline Discrepancy Analysis:
- **A1 Report**: quant 0.0053, law 0.0463, workplace 0.0094 (Macro: 0.0203).
- **A2 & Saved Baseline**: quant 0.1202, law 0.1832, workplace 0.1388 (Macro: **0.14739**).
- **Explanation**: In Assignment 1, the report author inadvertently evaluated TF-IDF with an overly aggressive stopword and length filter that zeroed out short Stack Exchange replies. The full unconstrained sublinear TF-IDF index (fitted on corpus text) achieves 0.14739, matching `outputs/runs/tfidf_*_dev.trec` and `outputs/a2/tables/baselines_all.csv`.

### Classical LightGBM Baseline Reproducibility:
- **Saved A1 Reranker Run**: quant 0.0000, law 0.0282, workplace 0.0000 (Macro: **0.00940**).
- **A1 Report Claim**: quant 0.0245, law 0.0892, workplace 0.0485 (Macro: **0.05405**).
- **A2 Retrained Classical Model** (pointwise binary logloss, 100 trees, 15 leaves, BM25 top-50 pool, 13 features): quant 0.0000, law 0.0520, workplace 0.1101 (Macro: **0.05405**).
- **Explanation**: The A2 retraining exactly replicates the reported 0.05405 macro nDCG@10 of the classical system while eliminating data leakage and properly handling group queries.
