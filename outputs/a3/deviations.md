# Protocol Deviations from Assignment 2

## D1: BM25 Preprocessing & Length-Normalization Fix + `eval_utils.py` Zero-Score Bug Fix

- **Finding**: `starter_kit/starter_kit/bm25.py` ($k_1=0.9, b=0.4$, alphanumeric regex, no HTML stripping, no stopword removal) reproduces `0.01588` Macro nDCG@10 on `quant/law/workplace` dev bit-for-bit. Official upstream Lucene BM25 (`BASELINE_RESULTS.md`) achieves `0.1147` across all 13 domains, but only `0.0347` on `quant/law/workplace` (`quant=0.0237, law=0.0574, workplace=0.0230`). On StackExchange posts (median 145–151 tokens, max >30k), retaining `<p>` tags and English stopwords with weak length normalization ($b=0.4$) severely biases BM25 toward multi-thousand-token outlier documents.
- **Action / Deviation**:
  1. Fixed latent rank-inversion bug in `src/a2/eval_utils.py` (`evaluate_run_per_query`) where `score == 0.0` was unconditionally rewritten to `float(10000 - rank)` even when positive scores existed.
  2. Added `BM25-Clean` (HTML tag removal `<[^>]+>`, English stopword removal, $k_1=1.2, b=0.75$, BM25+ IDF) alongside the raw StarterKit BM25 (`0.0159`) for full continuity.
  3. Re-ran affected downstream baselines (`RRF-Clean`, `RRF-Clean512`), A3 union candidate pools (`data/processed/a3/candidates_clean{256,512}_{train,dev}.parquet`), and Classical LightGBM on `BM25-Clean@50` (`outputs/a3/tables/bm25_sanity_reruns.csv`), leaving `outputs/a2/` untouched.

## D2: First-Stage Pool Upgrade, Score Interpolation, and Residual / Small-$N$ Regularization

- **Finding**: Proposed-A2 (`0.1875` at 256, `0.2118` at 512) underperformed Frozen Dense-512 (`0.2711`) because unconstrained LightGBM trees (`num_leaves=31`, `min_child_samples=5`) overfit 73 train queries on length and noisy raw-BM25 features.
- **Action / Deviation**: Evaluated `Dense-512@100` and `Clean-Union-512` pools with score interpolation, residual `init_score` boosting, and small-$N$ regularization via 5-fold grouped CV on train queries only, selecting `Proposed-A3` (`3b_dense512_interp_a`, `alpha=0.3`) strictly by CV.

## D3: Cross-Encoder Inference Offload (`BAAI/bge-reranker-base` on Colab T4 GPU)

- **Finding**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M params) ran cleanly on local 8-core CPU (`182.75s` for 1,600 dev pairs = `5,710.8 ms/query`; `405.31s` for 3,650 train pairs = `5,552.2 ms/query`). However, `BAAI/bge-reranker-base` (278M params, 1.11 GB) stalled during local HuggingFace HTTPS download (`HF_HUB_DISABLE_XET=1`) and was projected to exceed 25 minutes on CPU.
- **Action / Deviation**: Executed `BAAI/bge-reranker-base` top-50 scoring on Google Colab T4 GPU (`colab/run_bge_reranker_gpu.py`: `10.03s` dev = `313.3 ms/query`, `19.81s` train = `271.4 ms/query`), cached scores locally in `data/processed/a3/ce_cache/`, and performed all downstream LambdaRank fusion and evaluation locally on CPU.

## D4: Partial 6-Domain Scaling vs Full 13-Domain Track-1 Corpus

- **Finding**: Full 13-domain Track-1 spans `1,167,159` documents (`2.86 GB` raw `documents.jsonl`, including `history` = `777.1 MB` alone, `hsm` = `426.1 MB`, `politics` = `313.6 MB`, `genealogy` = `304.7 MB`, `travel` = `257.4 MB`) and `519` dev queries. Measured Colab T4 fp16 512-token bi-encoder + CE throughput was `4.35s / 1k docs` (`iota`: `9,680` docs in `48.3s`; `cardano`: `47,509` docs in `193.8s`; `monero`: `53,955` docs in `241.8s`). At this T4 rate, the remaining 7 domains (`~951k` docs / `2.52 GB`) require `~70–90` continuous GPU minutes, while Colab `H100` was unentitled and `A100`/`L4` timed out on allocation (`task-730`, `task-759`, `task-864`). Locally, the 16 GB RAM CPU laptop cannot encode `1.17M` 512-token docs within reasonable wall time (~15–20 hours projected) and risks pagefile exhaustion.
- **Action / Deviation**: Evaluated all 5 deterministic dense + cross-encoder systems across **6 Track-1 domains** (`quant`, `law`, `workplace`, `iota`, `cardano`, `monero`; `215,878` docs, `69` dev queries) with incremental domain artifact saving, comparing directly against Official Lucene BM25 on the identical 6-domain slice (`0.0950` macro nDCG@10) and referencing `0.1147` over all 13 domains (`outputs/a3/tables/scale_6domains.csv`).

