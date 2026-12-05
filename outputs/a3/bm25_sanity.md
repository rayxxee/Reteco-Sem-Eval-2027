# BM25 Sanity Check & Root-Cause Diagnostic (Assignment 3)

## 1. Executive Summary

- **Is `0.01588` a pipeline bug in `src/a2/run_baselines.py`?** **No** with respect to `starter_kit/starter_kit/bm25.py`: A2's saved BM25 runs match `starter_kit/bm25.py` ($k_1=0.9, b=0.4$) bit-for-bit across all 3 dev domains (`quant=0.00000`, `law=0.02926`, `workplace=0.01837`, macro=`0.01588`).
- **Why is `0.01588` so much lower than Official Lucene BM25 (`0.1147`) and TF-IDF (`0.14739`)?** Two distinct causes:
  1. **Domain selection skew (`0.1147` 13-domain vs `0.0347` 3-domain)**: Per `starter_kit/starter_kit/BASELINE_RESULTS.md`, the official Lucene BM25 baseline (`official_baseline.py`, pyserini + gensim) scores `0.1147` across all 13 domains (boosted by `iota=0.3309`, `politics=0.2625`, `hsm=0.2489`), but only **`0.0347`** on our 3 selected domains (`quant=0.0237`, `law=0.0574`, `workplace=0.0230`).
  2. **Tokenization & length-normalization failure in `starter_kit/bm25.py` vs TF-IDF / Lucene**: `starter_kit/bm25.py` keeps HTML `<p>` tags, retains all English stopwords (`the`, `is`, `of`, `to`, `p`), does not deduplicate query TF, and uses weak length normalization ($b=0.4$). Because StackExchange queries average 140–208 tokens, unstopped common words + `<p>` dominate BM25 scores and promote ultra-long corpus documents (3,600–31,000 tokens vs ~100–170 token gold answers). Stripping HTML, removing English stopwords, and restoring standard Okapi length normalization ($k_1=1.2, b=0.75$) raises BM25 macro nDCG@10 on `quant/law/workplace` dev by **8.7×** from **`0.01588` to `0.13763`** (`quant=0.0920`, `law=0.0973`, `workplace=0.2236`), matching TF-IDF (`0.14739`) and raising Recall@50 from `0.1172` to `0.3475`.
- **Latent Scorer Bug Found**: `src/a2/eval_utils.py` line 57 mapped `score == 0.0` to `float(10000 - rank)`, which silently promoted zero-score documents above positive-score documents if any run contained exact `0.0` scores. No A2 BM25/TF-IDF run had `0.0` scores, so A2 numbers were unaffected, but the bug is fixed and covered by a unit test.

## 2. Environment Check for `starter_kit/starter_kit/official_baseline.py`

Local execution of `official_baseline.py` (which requires Java + `pyserini` Lucene analyzer + `gensim`) was checked on this Windows 11 host:
- `pyserini`: `missing (ModuleNotFoundError)`
- `gensim`: `missing (ModuleNotFoundError)`
- `pytrec_eval`: `installed`
- `rank_bm25`: `installed`
- `sklearn`: `installed`
- `java`: `missing`

Because `java`, `pyserini`, and `gensim` are absent locally, `official_baseline.py` cannot run natively here; its exact upstream per-domain dev results on data v1.1 are read directly from `starter_kit/starter_kit/BASELINE_RESULTS.md` (`quant=0.0237`, `law=0.0574`, `workplace=0.0230`, 3-domain macro=`0.0347`, 13-domain macro=`0.1147`).

## 3. Audit of Pipeline Integrity (A2 `run_baselines.py` vs Starter Kit)

| Domain | Docs | `dup_map` keys | Missing qrels | `qrels` vs `examples` diff | Gold in `dup_map` | Top10 in `dup_map` | A1==A2 | Zero scores | Ties | Non-desc | BM25 (`eval_utils`) | BM25 (`scorer.py`) | Official Lucene (`BASELINE_RESULTS`) | TF-IDF (`eval_utils`) | TF-IDF (`scorer.py`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| quant | 25,040 | 3,745 | 0 | 0 | 0 | 0 | True | 0 | 0 | 0 | 0.00000 | 0.00000 | 0.0237 | 0.12021 | 0.12021 |
| law | 36,110 | 7,178 | 0 | 0 | 0 | 0 | True | 0 | 12 | 0 | 0.02926 | 0.02926 | 0.0574 | 0.18319 | 0.18184 |
| workplace | 43,584 | 21,075 | 0 | 0 | 0 | 0 | True | 0 | 1 | 0 | 0.01837 | 0.01837 | 0.0230 | 0.13878 | 0.13878 |
| **Macro (3 domains)** | **104,734** | **31,998** | **0** | **0** | **0** | **0** | **True** | **0** | **13** | **0** | **0.01588** | **0.01588** | **0.0347** | **0.14739** | **0.14694** |

### Diagnostic Notes on Audit Checks
- **Doc-ID mapping & `duplicate_map.json`**: Zero missing gold doc IDs; zero removed `duplicate_map.json` keys appear in gold qrels or top-10 retrieved docs. Data v1.1 is already cleanly deduplicated.
- **Qrels & run sorting**: `qrels_dev.txt` matches `examples_dev.jsonl` `gold_ids` with 0 discrepancies. Saved TREC run files are strictly descending with 0 inversions.
- **Tie-breaking (`eval_utils.py` vs `scorer.py`)**: Identical on BM25 (`0.01588`). Minor tie-order difference on TF-IDF `law` (`0.18319` vs `0.18184`): `law` `103498_834`: `eval_utils=0.26688` vs `scorer.py=0.25202` (tie at rank 4/5 with score `0.259779`; rank 5 is gold).
- **Length bias evidence (unstopped stopwords + `b=0.4`)**:
- **quant** (`83939_1059`, query len=306 ws): BM25 top-3 lengths=[98, 595, 31079] vs gold lengths=[170, 130]
- **law** (`106562_822`, query len=88 ws): BM25 top-3 lengths=[13746, 8401, 5394] vs gold lengths=[159, 86, 109]
- **workplace** (`200148_1194`, query len=164 ws): BM25 top-3 lengths=[3648, 6236, 30769] vs gold lengths=[171]

## 4. Controlled BM25 Preprocessing & Parameter Ablation (Dev)

| BM25 Variant | quant nDCG@10 | law nDCG@10 | workplace nDCG@10 | Macro nDCG@10 (`eval_utils`) | Macro nDCG@10 (`scorer.py`) | Macro Recall@50 | Macro Recall@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| StarterKit BM25 (raw, noSW, k1=0.9, b=0.4, BM25+) | 0.00000 | 0.02926 | 0.01837 | **0.01588** | 0.01588 | 0.1172 | 0.1828 |
| Raw + Okapi clip0 IDF (k1=0.9, b=0.4) | 0.00000 | 0.03169 | 0.02133 | **0.01767** | 0.01767 | 0.1399 | 0.1889 |
| Raw + Okapi length norm (k1=1.2, b=0.75, BM25+) | 0.01934 | 0.05468 | 0.08186 | **0.05196** | 0.05173 | 0.1788 | 0.2465 |
| Clean (noHTML + English SW, k1=0.9, b=0.4) | 0.03869 | 0.03330 | 0.11132 | **0.06110** | 0.06092 | 0.3040 | 0.3374 |
| Clean + dedup query (k1=0.9, b=0.4) | 0.00000 | 0.00000 | 0.09778 | **0.03259** | 0.03259 | 0.2490 | 0.2813 |
| Clean + Okapi params (k1=1.2, b=0.75) | 0.09197 | 0.09733 | 0.22358 | **0.13763** | 0.13718 | 0.3475 | 0.4263 |
| Clean + Okapi params + dedup query (k1=1.2, b=0.75) | 0.03869 | 0.02610 | 0.20677 | **0.09052** | 0.08981 | 0.3354 | 0.3586 |

## 5. Impact of BM25-Clean Fix on Affected Baselines, Candidate Pools, and Classical LightGBM

### Candidate Pool Gold Recall (Dev Macro)
- **A2 Raw BM25@50 Recall**: `0.1172` → **A3 BM25-Clean@50 Recall**: **`0.3475`**
- **A2 Union (Raw BM25 + Dense-256) Recall**: `0.6737` → **A3 Clean-Union-256 Recall**: **`0.7510`**
- **A3 Clean-Union-512 (BM25-Clean@100 + Dense-512@100) Recall**: **`0.7177`** (vs Dense-512@100 alone: `0.6252`)

### Re-run Comparison Table (`outputs/a3/tables/bm25_sanity_reruns.csv`)

| System | quant | law | workplace | Macro nDCG@10 | Recall@10 | Recall@100 | MAP@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 (StarterKit raw, A2) | 0.0000 | 0.0293 | 0.0184 | **0.0159** | 0.0328 | 0.1828 | 0.0055 | 0.0207 |
| BM25-Clean (noHTML+SW, k1=1.2, b=0.75) | 0.0920 | 0.0973 | 0.2236 | **0.1376** | 0.1843 | 0.4263 | 0.0871 | 0.1861 |
| Classical LGBM (A2: BM25-Raw@50) | 0.0000 | 0.0520 | 0.1101 | **0.0541** | 0.0717 | N/A | 0.0333 | 0.0705 |
| Classical LGBM (BM25-Clean@50, 5 seeds) | 0.0218 ± 0.0000 | 0.0713 ± 0.0000 | 0.2226 ± 0.0000 | **0.1052 ± 0.0000** | 0.1520 ± 0.0000 | 0.3475 ± 0.0000 | 0.0630 ± 0.0000 | 0.1380 ± 0.0000 |
| RRF (BM25-Raw + Dense-256, A2) | 0.0571 | 0.2370 | 0.1745 | **0.1562** | 0.2712 | 0.5290 | 0.0904 | 0.1518 |
| RRF-Clean (BM25-Clean + Dense-256) | 0.1000 | 0.2557 | 0.3179 | **0.2245** | 0.3061 | 0.5856 | 0.1475 | 0.2917 |
| RRF-Clean512 (BM25-Clean + Dense-512) | 0.1000 | 0.2429 | 0.3438 | **0.2289** | 0.3197 | 0.6023 | 0.1493 | 0.2914 |
| Frozen Dense-256 (bge-small) | 0.0919 | 0.3697 | 0.2676 | **0.2431** | 0.3588 | 0.6465 | 0.1649 | 0.2591 |
| Frozen Dense-512 (bge-small) | 0.0924 | 0.3634 | 0.3575 | **0.2711** | 0.3740 | 0.6253 | 0.1930 | 0.3102 |
