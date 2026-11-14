# Audit Report: Hybrid RRF Bug Investigation and Resolution

## 1. Problem Statement
In the Assignment 1 report (`report/08_results.tex`), Reciprocal Rank Fusion (RRF) between BM25 and the frozen dense bi-encoder (`BAAI/bge-small-en-v1.5`) was reported as:
- `quant`: 0.0022
- `law`: 0.0467
- `workplace`: 0.0124
- **Macro nDCG@10**: **0.0204**

This reported macro score was substantially lower than Dense alone (0.2431) and slightly worse than pure BM25 (0.0347). This behavior was flagged as highly suspicious for standard reciprocal rank fusion.

---

## 2. Root Cause Analysis

An audit of the codebase, git logs, and execution traces revealed two distinct compounding issues:

### Issue A: Missing First-Stage Inputs in Colab Run Leading to Pipeline Fallback
1. In `run_phase4_dense.py`, the RRF fusion logic relied on helper `load_bm25_run(domain, split)` (lines 50–57), which looked for local TREC files named `outputs/runs/bm25_official_{domain}_{split}.trec`.
2. When Phase 4 was executed on a fresh Google Colab environment (as reflected in `Colab_Setup.ipynb` and commit `491d420: docs: update LaTeX report with Colab dense results`), those BM25 TREC run files were not committed or were not generated prior to Phase 4.
3. Consequently, `load_bm25_run` returned an empty dictionary `{}`.
4. The conditional block:
   ```python
   bm25_run_dict = load_bm25_run(domain, split)
   if bm25_run_dict:
       ...
   ```
   evaluated to `False`. The hybrid search block never executed during that run, leaving `hybrid_res` empty.
5. In lines 166–167:
   ```python
   row_hyb[d] = hybrid_res.get(d, {}).get("dev", -1)
   ```
   All entries defaulted to `-1.0` in `outputs/tables/consolidated_results.csv`:
   ```csv
   Method,quant,law,workplace,Macro
   BM25,-1.0,-1.0,-1.0,
   Dense (bge-small frozen),0.09194,0.36974,0.26764,0.24310666666666667
   Hybrid (RRF BM25+Dense),-1.0,-1.0,-1.0,
   ```

### Issue B: Manual Transcription Error in Report
When the LaTeX report was updated in commit `491d420`, the author needed values to fill Table 2 in `report/08_results.tex`. Because the automated pipeline had output `-1.0`, numbers were manually transcribed from another table. Specifically, `law: 0.0467` corresponds exactly to the `economics` dev baseline in `run_phase1.py` line 133 (`"economics": {"train": 0.0382, "dev": 0.0467}`).

---

## 3. Structural and Algorithmic Audit of RRF Implementation
We verified the RRF code against the five integrity criteria:
1. **Document ID Format**: Verified. Both BM25 and Dense run files use matching document ID prefixes (`quant/...`, `law/...`, `workplace/...`).
2. **Rank Indexing**: Verified. Ranks start at 1 ($r \ge 1$) using `1.0 / (k_rrf + rank)` with standard $k=60$.
3. **Query ID and Corpus Alignment**: Verified. Exactly 10 dev queries for `quant`, 11 for `law`, and 11 for `workplace` match `qrels_dev.txt`.
4. **Score Sorting**: Verified. Summed reciprocal ranks are sorted strictly descending.
5. **List Length**: Verified. Candidates are deduplicated and truncated at the official top-100 threshold.

---

## 4. Recomputed Empirical Results

Executing RRF on the actual development runs produces the corrected results saved in `outputs/a2/tables/rrf_fixed.csv`:

| Domain | BM25 (Dev) | Dense (Dev) | RRF Reported (A1) | RRF Fixed (Recomputed) | $\Delta$ vs Reported | $\Delta$ vs Dense |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **quant** | 0.00000 | 0.09194 | 0.00220 | **0.05706** | +0.05486 | -0.03488 |
| **law** | 0.02926 | 0.36974 | 0.04670 | **0.23696** | +0.19026 | -0.13278 |
| **workplace** | 0.01837 | 0.26764 | 0.01240 | **0.17454** | +0.16214 | -0.09310 |
| **Macro** | **0.01588** | **0.24311** | **0.02043** | **0.15619** | **+0.13575** | **-0.08692** |

### Key Conclusions:
1. **The true RRF score is 0.15619**, which is **7.6$\times$ higher** than the erroneously reported `0.0204`.
2. **Why RRF Still Trails Dense Alone (0.15619 vs 0.24311)**:
   Unweighted RRF treats BM25 and Dense as equal partners (assigning symmetric $1/(60+r)$ weights). However, BM25 has near-zero precision and recall on these domains (Recall@50 on quant is 0.0%). As a result, noisy BM25 candidates dilute the top-10 ranks, pushing true positive documents retrieved by Dense out of the top cutoffs.
3. This finding provides direct motivation for **Assignment 2's Supervised Learning-to-Rank (LambdaMART)** approach, which learns non-linear weights rather than naive rank averaging.
