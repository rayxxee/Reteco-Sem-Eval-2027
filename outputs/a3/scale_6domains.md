# Scaling Evaluation Across 6 RETECO Track-1 Domains (69 Dev Queries)

Evaluated domains: `quant`, `law`, `workplace`, `iota`, `cardano`, `monero` (partial 13-domain scaling per Deviation D4; remaining 7 domains require >90 min Colab T4 runtime or unavailable A100 quota).

## 6-Domain Macro Comparison vs Official Lucene BM25 (`0.0950` Direct / `0.1147` 13-Domain Reference)

| System | Macro nDCG@10 | Recall@10 | Recall@100 | MAP@10 | MRR | $\Delta$ vs BM25-6D | $\Delta$ vs BM25-13D |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official Lucene BM25 (6-dom direct, BASELINE_RESULTS.md) | **0.0950** | N/A | N/A | N/A | N/A | +0.0000 | -0.0198 |
| Frozen Dense-512 (bge-small) | **0.3024** | 0.3734 | 0.6628 | 0.2211 | 0.3868 | +0.2075 | +0.1877 |
| CE (MiniLM-L-6-v2) top-20 | **0.3181** | 0.3817 | 0.6628 | 0.2385 | 0.4136 | +0.2231 | +0.2034 |
| CE (MiniLM-L-6-v2) top-30 | **0.3177** | 0.3969 | 0.6628 | 0.2309 | 0.4053 | +0.2227 | +0.2030 |
| CE (bge-reranker-base) top-20 | **0.2648** | 0.3530 | 0.6628 | 0.1866 | 0.3248 | +0.1698 | +0.1501 |
| CE (bge-reranker-base) top-30 | **0.2659** | 0.3686 | 0.6628 | 0.1835 | 0.3199 | +0.1710 | +0.1512 |

Colab `Tesla T4` encoded **111,144** additional documents (`iota`, `cardano`, `monero`) in **483.8s** (4.35s / 1k docs), bringing total evaluated scale to **215,878** corpus documents.
