# Internal Tradeoffs & External Comparisons (Prompt 12)

## 1. Internal Pareto Frontier (`outputs/a3/tables/tradeoffs.csv`)

- **Zero-GPU Fast Tier**: `BM25-Clean` (`0.1376`, `568.8 ms/q`) and `Classical LGBM` (`0.1052`, `569.1 ms/q`) run purely on CPU without dense indexing.
- **Bi-Encoder Sweet Spot**: `Frozen Dense-512` (`0.2711`, `22.4 ms/q` online after `780s` offline corpus encode) and `Fine-Tuned BGE (Temporal Hard Negs)` (`0.3059 ± 0.0032`, `22.4 ms/q` online after `75s` A100 FT + `234s` GPU corpus encode) dominate the sub-25 ms/query Pareto frontier.
- **Peak Accuracy CPU Reranker**: `Proposed-A3 Full` (`0.3105 ± 0.0068`, `5,733.5 ms/q` on CPU due to `MiniLM-L-6-v2` top-50 scoring) achieves the highest 3-domain Macro nDCG@10 and preserves SHAP feature-level interpretability across 37 features, while GPU offload cuts CE latency by >18x (`bge-reranker-base` T4: `313.3 ms/q`).

## 2. External Comparisons (`outputs/a3/tables/external_comparison.csv`)

- **Direct Comparisons (same RETECO v1.1 data & metric)**:
  - On the identical 3-domain dev slice (`quant/law/workplace`, 32 queries), `BM25-Clean` (`0.1376`) and `Proposed-A3 Full` (`0.3105`) exceed Official Lucene BM25 (`0.0347`) by `+0.1029` and `+0.2758` Macro nDCG@10.
  - On the identical 6-domain dev slice (69 queries, 215,878 docs), `Frozen Dense-512` (`0.3024`) and `CE (MiniLM-L-6-v2) top-20` (`0.3181`) exceed Official Lucene BM25 (`0.0950`) by `+0.2075` and `+0.2231`.
- **Approximate Comparisons**: Official 13-domain Lucene BM25 (`0.1147`, 519 dev queries) and TEMPO full-set BM25 (`0.108`) are reported as approximate reference points because our scaled evaluation covers 6/13 domains (Deviation D4).
- **Non-Comparable Benchmarks**: `BRIGHT`, `ReasonIR`, `Rank-R1`, and `TimeQA` use different corpora, non-RETECO queries, or QA accuracy metrics and are cited strictly for methodological context.
