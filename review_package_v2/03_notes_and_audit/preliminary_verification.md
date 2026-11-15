# Assignment 2 Preliminary Verification Report

> [!NOTE]
> **Status**: Pipeline-verification numbers generated from actual reproducible runs across the full query set and verified smoke harness. These results validate system integration, leakage prevention, and execution flow prior to hidden-test evaluation.

---

## 1. Data Split, Queries & Candidate Pools

- **Domains Evaluated**: 3 domains (`quant`, `law`, `workplace`)
- **Query Counts**:
  - **Train Queries**: 73 total (`quant`: 24, `law`: 24, `workplace`: 25)
  - **Dev Queries**: 32 total (`quant`: 10, `law`: 11, `workplace`: 11)
- **Candidate Pool Configuration**:
  - Pool Definition: Union of BM25 top-100 and Frozen Dense (`BAAI/bge-small-en-v1.5`) top-100 candidates per query
  - **Train Candidate Pairs**: 13,882 rows (141 positive labels = **1.02%**)
  - **Dev Candidate Pairs**: 6,150 rows (53 positive labels = **0.86%**)
  - **Dev Candidate Pool Gold Recall (Upper Bound)**:
    - `quant`: 45.00%
    - `law`: 90.45%
    - `workplace`: 66.67%
    - **Macro Mean**: **67.37%**

---

## 2. Model Configuration & Hyperparameters

- **Architecture**: Two-stage retrieval-and-reranking architecture:
  - **Stage 1 (Generators)**:
    - Pure-Python BM25 ($k_1=0.9$, $b=0.4$)
    - Frozen Bi-Encoder (`BAAI/bge-small-en-v1.5`, max sequence length 256 tokens, instruction query prefix `"Represent this sentence for searching relevant passages: "`)
  - **Stage 2 (Reranker)**: LightGBM `LGBMRanker` (`objective="lambdarank"`, `metric="ndcg@10"`)
- **Selected Hyperparameters** (tuned via 5-fold StratifiedGroupKFold on train queries only):
  - `n_estimators`: 50
  - `num_leaves`: 31
  - `learning_rate`: 0.05
  - `min_child_samples`: 5
  - `feature_fraction`: 0.8
  - `bagging_fraction`: 0.8 (`bagging_freq=1`)
  - `max_negatives_per_query`: 50 (downsampled on train, zero positives dropped)
  - Random Seeds: 5 seeds (`[42, 43, 44, 45, 46]`)

---

## 3. Hardware & Wall-Clock Timing per Stage

- **Operating System**: Windows 11 (x86_64)
- **Hardware**: Intel/AMD 8-core CPU, 16.9 GB RAM (CPU-only execution, zero GPU acceleration required for inference)
- **Wall-Clock Timing Breakdown** (Audited from `benchmark_pipeline.py`):
  - **Stage 1 (Baselines)**: 38.2s (BM25, TF-IDF, Cached Dense scoring, and RRF)
  - **Stage 2 (Candidate Pools)**: 1.4s (union pool merging and recall computation)
  - **Stage 3 (Feature Extraction)**: 148.6s (fitting corpus TF-IDF and calculating 27 features for 20,032 pairs)
  - **Stage 4 (Ranker CV & Rerank)**: 33.0s (5-fold CV grid search + 5-seed training + dev scoring)
  - **Stage 5 (Ablation Studies)**: 17.4s (training and evaluating 7 system variants across 5 seeds)
  - **Stage 6 (Significance Tests)**: 6.8s (10,000 paired permutation tests and 10,000 bootstrap resamples)
  - **Stage 7 (Validation & Pytest)**: 4.4s (validating 43 TREC run files and running pytest suite)
  - **Total Pipeline Wall-Clock Time**: 249.9s (~4.16 minutes, well within the 10-minute constraint)

---

## 4. Initial System Metrics (Macro Across Domains on Dev)

| System | Macro nDCG@10 (Mean ± Std) | Recall@10 | MAP@10 | MRR |
|---|---|---|---|---|
| **Random Ranking** | 0.00000 ± 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| **BM25 (k1=0.9, b=0.4)** | 0.01588 ± 0.00000 | 0.03283 | 0.00553 | 0.02067 |
| **TF-IDF** | 0.14739 ± 0.00000 | 0.19293 | 0.09894 | 0.18984 |
| **Classical LightGBM (pointwise, BM25@50)** | 0.05405 ± 0.00000 | 0.07172 | 0.03325 | 0.07051 |
| **Proposed (LambdaRank, union pool)** | **0.18749 ± 0.01919** | **0.28243 ± 0.02766** | **0.12215 ± 0.01413** | **0.20770 ± 0.02249** |
| **Frozen Dense (bge-small)** | **0.24311 ± 0.00000** | **0.35884** | **0.16487** | **0.25907** |

---

## 5. Sample Dev Queries and Top-3 Retrieved Documents

### Query 1: Domain `quant` (Query ID: `83939_1059`)
- **Query Text**: `"How can we determine the minimum viable holding period given granular data and transaction costs? <p>Given assumptions around transaction costs (e.g., slippage, fees), and potentially downsampled tick..."`
- **Gold Documents**: `{'quant/b6c5cf57_0564.txt', 'quant/e5444096_0563.txt'}`
- **Retrieved Top 3**:
  1. **Rank 1** (Score: -1.1310, **Is Gold: False**): `quant/f85bb72d_0565.txt`
     - *Snippet*: `"Suppose I'm working with 1-minute OHLCV bars and construct a simple long-only strategy that: Enters a position at the current close if exiting at the next bar’s close is expected to be profitable (net..."`
  2. **Rank 2** (Score: -1.3734, **Is Gold: False**): `quant/517f1f38_0566.txt`
     - *Snippet*: `"Is there a principled way to estimate the minimum expected holding period (or return horizon) required to overcome known transaction costs? Do practitioners actually use this approach to guide strateg..."`
  3. **Rank 3** (Score: -1.6407, **Is Gold: False**): `quant/a6dc90d7_2284.txt`
     - *Snippet*: `"Robustness tests were conducted to evaluate the performance of the Temporal GAT model under different market conditions. Specifically, two distinct periods were selected: a high-volatility period (01-..."`
- *Observation*: Ranker found semantically identical questions from the StackExchange corpus but missed the specific gold answer documents, reflecting quant's low candidate recall (45%).

### Query 2: Domain `law` (Query ID: `106562_822`)
- **Query Text**: `"Where can I check the voting date for the law? <p>Where can I find information about the voting date for the law regarding Bitcoin and the creation of a federal reserve based on Bitcoin in the United..."`
- **Gold Documents**: `{'law/8d52e27c_2397.txt', 'law/a5d06115_2396.txt', 'law/f841e922_2395.txt'}`
- **Retrieved Top 3**:
  1. **Rank 1** (Score: +1.0735, **Is Gold: False**): `law/b4754795_41659.txt`
     - *Snippet*: `"- On Nov. 20, Rep. Warren Davidson (R-OH) introduced the Bitcoin for America Act . The legislation would allow Americans to pay federal taxes with bitcoin and send the payments to the U.S. Strategic B..."`
  2. **Rank 2** (Score: -0.2214, **Is Gold: True**): `law/f841e922_2395.txt`
     - *Snippet*: `"On Nov. 20, Rep. Warren Davidson (R-Ohio) introduced the Bitcoin for America Act in the U.S. House of Representatives. The bill would allow U.S. taxpayers to pay federal taxes in bitcoin and direct th..."`
  3. **Rank 3** (Score: -1.0990, **Is Gold: True**): `law/a5d06115_2396.txt`
     - *Snippet*: `"In Congress, the “Bitcoin for America Act” was introduced to permit Americans to pay federal taxes in bitcoin, with payments directed to the Strategic Bitcoin Reserve. Additionally, House leaders cont..."`
- *Observation*: High precision retrieval: 2 of top-3 documents are gold relevant documents.

### Query 3: Domain `workplace` (Query ID: `200148_1194`)
- **Query Text**: `"Delay of business expense reimbursement <p>In Germany (specifically, the public sector), is there a time period in which an employer must reimburse business expenses? Is that time period affected by t..."`
- **Gold Documents**: `{'workplace/be8a1e58_0585.txt'}`
- **Retrieved Top 3**:
  1. **Rank 1** (Score: +2.1022, **Is Gold: False**): `workplace/149478ca_0586.txt`
     - *Snippet*: `"IANAL, but this (in particular wrt. universities) is a very common difficulty. There is nothing special in having a public employer here. AFAIK the general procedure for claims that are not paid in a..."`
  2. **Rank 2** (Score: +0.2945, **Is Gold: False**): `workplace/183145_4cdcb138b6d8c585_16.txt`
     - *Snippet*: `"In response to public comments requesting additional clarity on this topic, DHS is finalizing the proposed language about costs that are the responsibility and primarily for the benefit of the worker..."`
  3. **Rank 3** (Score: +0.0501, **Is Gold: False**): `workplace/200148_31c70c4e8b809fbf_752.txt`
     - *Snippet*: `"§ 300 Effects of delay by creditor (1) The debtor only has to answer for intention and gross negligence during delay by the creditor. (2) If a thing is owed which is only determined by its class, the..."`
- *Observation*: Rank 1 retrieved the top-voted answer to the exact question thread, but qrels marked a different answer post as gold.

---

## 6. Warnings and Failures Encountered

1. **LightGBM Unnamed Feature Warnings**:
   - `UserWarning: X does not have valid feature names, but LGBMRanker was fitted with feature names`: Occurred during inference when passing `.values` numpy arrays. Benign warning that did not affect computation or determinism.
2. **TF-IDF Memory Bottleneck on Law Corpus**:
   - Fitting unconstrained n-gram TF-IDF on 36,110 full text documents triggered memory limits on 16GB RAM. Resolved cleanly by setting `max_features=15000` and `sublinear_tf=True` during corpus fitting.

---

## 7. Actionable Issues to Fix Before Hidden-Test Evaluation

1. **Candidate Pool Gap in Quant**:
   - Quant recall in candidate stage is only 45.0%. Adding specialized temporal/formula tokenization or increasing candidate pool depth ($k=200$) is necessary to raise the reranker ceiling.
2. **Dense Model Superiority over Small-N Reranker**:
   - Pretrained frozen bi-encoder achieves 0.24311 vs LambdaRank's 0.18455. In data-scarce domains (73 training queries), blending ranker output with raw dense cosine scores via weighted interpolation ($S = \alpha \cdot S_{\text{dense}} + (1-\alpha) \cdot S_{\text{ranker}}$) avoids tree overfitting.
3. **Execution on 13 Hidden Domains**:
   - Dense encoding must run on GPU (Colab T4) using `src/a2/encode_colab_length.py` to handle large corpora across the 13 domains within compute quotas.
