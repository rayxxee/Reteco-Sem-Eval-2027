# Protocol Deviations from Assignment 2

## D1: BM25 Preprocessing & Length-Normalization Fix + `eval_utils.py` Zero-Score Bug Fix

- **Finding**: `starter_kit/starter_kit/bm25.py` ($k_1=0.9, b=0.4$, alphanumeric regex, no HTML stripping, no stopword removal) reproduces `0.01588` Macro nDCG@10 on `quant/law/workplace` dev bit-for-bit. Official upstream Lucene BM25 (`BASELINE_RESULTS.md`) achieves `0.1147` across all 13 domains, but only `0.0347` on `quant/law/workplace` (`quant=0.0237, law=0.0574, workplace=0.0230`). On StackExchange posts (median 145–151 tokens, max >30k), retaining `<p>` tags and English stopwords with weak length normalization ($b=0.4$) severely biases BM25 toward multi-thousand-token outlier documents.
- **Action / Deviation**:
  1. Fixed latent rank-inversion bug in `src/a2/eval_utils.py` (`evaluate_run_per_query`) where `score == 0.0` was unconditionally rewritten to `float(10000 - rank)` even when positive scores existed.
  2. Added `BM25-Clean` (HTML tag removal `<[^>]+>`, English stopword removal, $k_1=1.2, b=0.75$, BM25+ IDF) alongside the raw StarterKit BM25 (`0.0159`) for full continuity.
  3. Re-ran affected downstream baselines (`RRF-Clean`, `RRF-Clean512`), A3 union candidate pools (`data/processed/a3/candidates_clean{256,512}_{train,dev}.parquet`), and Classical LightGBM on `BM25-Clean@50` (`outputs/a3/tables/bm25_sanity_reruns.csv`), leaving `outputs/a2/` untouched.
