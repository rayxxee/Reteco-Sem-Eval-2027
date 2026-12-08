# A3 (hybrid) error analysis: Phase 5

**Generated from:** `src/a3/error_analysis_a3h.py` → `outputs/a3/hybrid/errors/`.

**Taxonomy and criteria:** fixed before labelling, in `outputs/a3/hybrid/error_taxonomy.md`.

**Systems analysed:** Dense-256 (frozen reference), S5 (A2 LambdaRank, 5 seeds), and Proposed (final) (α = 0.3, Dense-256 + MiniLM cross-encoder).

**Scope:**
- All numbers are on the **dev split** (32 queries: quant 10, law 11, workplace 11).
- A *failing* query has nDCG@10 = 0.
- For S5, a label counts if it holds in at least 3 of the 5 seeds.

> **Manual labels (E-ANNOT, E-MULTIHOP, false-positive ratings)** were labelled against the written criteria in `error_taxonomy.md`, fixed before inspection, in two passes: an initial labelling and a verification pass on the full texts (`errors/manual_labels.csv`: `rating` = initial, `final_label` = reported, with `changed` and `rationale`). They come from a single annotation process without inter-annotator agreement.

## 1. Category counts (automatic labels; `errors/error_counts.csv`)

| System | fails / 32 | E-RECALL | E-RANK | E-RANK-demoted | E-VOCAB | E-TRUNC | E-NOTATION | E-TEMPORAL | E-DUP |
|---|---|---|---|---|---|---|---|---|---|
| Dense-256 | 14 | 7 | 7 | 0 | 10 | 4 | 1 | 1 | 0 |
| S5 | 17 | 6 | 11 | 3 | 11 | 4 | 2 | 1 | 0 |
| Proposed (final) | 12 | 6 | 6 | 0 | 8 | 3 | 1 | 1 | 0 |

**How to read the table:**
- E-RECALL and E-RANK partition the failures: either no gold document is in the union pool, or gold is in the pool but below rank 10.
- The remaining labels can co-occur (`errors/cooccurrence.csv`).
- The E-VOCAB threshold (0.12078) was fixed on 208 train pairs before any dev labelling (`errors/error_thresholds.json`).

**By domain:**
- quant: most failures for every system (Dense-256 7/10, S5 8/10, Proposed (final) 6/10).
- law: 3, 4 and 3 failures (no E-RECALL at all).
- workplace: 4, 5 and 3.

**Findings:**
1. **A recall ceiling bounds every reranker.** 6–7 of the 32 dev queries have no gold document in the union pool (E-RECALL). This matches the pool-recall ceiling (union macro recall 0.674 on dev; quant 0.45). Reranking cannot fix these queries; only first-stage retrieval can.
2. **S5's extra failures are ranking failures.** S5 fails 3 more queries than Dense-256. All of the excess is E-RANK (11 vs 7), including 3 *E-RANK-demoted* queries, where dense had gold in the top 10 and S5 pushed it out.
3. **Proposed (final) fixes two of Dense-256's failures and adds none.** Both fixed queries were E-RANK failures for Dense-256: 83939_1059 (quant) rises 0 → 0.177 and 194500_1197 (workplace) rises 0 → 0.193.
   - E-RECALL is defined on each system's own candidate set: the dense top-100 for Dense-256, the union pool for the rerankers.
   - So one Dense-256 E-RECALL query has gold in the union pool but stays an E-RANK failure for Proposed (final). This is why the counts read 7/7 → 6/6.
4. **Vocabulary mismatch is common in failures.** E-VOCAB co-occurs with both E-RECALL (4) and E-RANK (4) among the 12 failures of Proposed (final). The gold documents often use different terms from the question; see the examples below.
5. **Two categories barely occur.** E-TEMPORAL (1 query) and E-DUP (0) are almost absent, which matches the coverage finding of Phase 4: temporal features fire on 3.3% of dev pairs.

## 2. Regressions (`errors/regressions.csv`)

### S5 < Dense-256 (10 of 32 queries)
- Per-pair TreeSHAP on the seed-42 model shows which features push the best-ranked gold document down relative to the documents S5 placed above it.
- **Dense features are the most frequent:** `dense_rank` or `dense_score_norm` is in the top 3 for **8/10** queries. The trees use the dense signal non-monotonically, so a high dense rank is sometimes penalised.
- **`len_doc` is in the top 3 for 6/10** (top 1 in 2/10). This points to a learned document-length shortcut, consistent with `len_doc` being the 4th most important feature by SHAP (Phase 4).
- `tfidf_cosine` is in the top 3 for 3/10.
- **Correction:** the Phase 4 entry in PROGRESS said "5 of the 10" for `len_doc`. A recount from `regressions.csv` gives 6/10 (top 3).

### Proposed (final) < Dense-256 (2 of 32 queries)
Each score is split into its dense term α·dense_norm and its CE term (1−α)·CE_norm.

**106440_824 (workplace):**
- The CE term favours a false positive over the gold document by 0.425, against a dense-term deficit of only 0.057.
- So the cross-encoder causes this regression: gold falls from rank 3 to 7.

**102997_839 (law):**
- Both terms favour gold over the top false positive, and the best gold rises from rank 2 to 1.
- nDCG@10 still drops from 0.637 to 0.559, because the query has several gold documents and the others move down.

## 3. Representative examples

Query text comes from Stack Exchange (via TEMPO/RETECO), licensed **CC BY-SA 4.0**. Titles are quoted, with attribution to the Stack Exchange network as distributed in the RETECO data. Documents are web pages with unknown licences, so they are **paraphrased, not quoted**.

**1. 79564_1066 (quant, Proposed (final) fails, E-RANK + E-ANNOT).**
- *"Subpar Results of Historical Portfolio Optimization with Few Assets."*
- The single gold document is a generic definition of portfolio optimisation.
- The top false positive is an empirical study of optimised vs equal-weighted (1/N) portfolios that blames small estimation samples. It addresses the question more directly than the gold.
- Rated *relevant* in both passes. This looks like a likely **incomplete-qrels** case.

**2. 78710_1068 (quant, E-RANK, same-thread distractors).**
- *"GARCH before and after a shock. How to test if volatilities are different?"*
- All three top false positives have ids beginning `78710_…`. They come from the question's own thread, discuss GARCH variants and volatility shocks, and are judged non-relevant.
- The gold is a short paragraph on volatility clustering. See §5.3.

**3. 77873_1071 (quant, E-VOCAB).**
- *"How to get returns when investment capital is changing?"*
- The question never names the concepts the gold documents use: time-weighted vs money-weighted returns and IRR.
- The retrieved documents discuss arithmetic vs geometric mean returns instead.
- This is a typical reasoning-intensive gap: the answer needs the *name* of a method the asker does not know.

**4–6.** For the remaining failures of Proposed (final), see `errors/manual_packet.md`, which gives the query, gold and top 3 false positives for all 12 failing queries. Their per-query labels are in `errors/error_labels.csv` and `errors/manual_labels.csv`.

## 4. Manual labels (two passes, single annotation process)

The criteria are those in `error_taxonomy.md` (E-ANNOT, E-MULTIHOP). They cover the 12 failing dev queries of Proposed (final), with the top 3 false positives for each.

<!-- MANUAL-SUMMARY:BEGIN (generated by src/a3/manual_labels_a3h.py) -->

| Item | Final (after verification pass) | Initial pass |
|---|---|---|
| False positives rated (36) | relevant 11, partially 17, not 8 | relevant 11, partially 16, not 9 |
| Queries with ≥ 1 FP rated *relevant* (E-ANNOT) | 7 / 12 | 7 / 12 |
| E-MULTIHOP | yes 3, no 9 | yes 5, no 7 |
| Same-thread FPs among the rated (5) | relevant 1, partially 3, not 1 | relevant 1, partially 2, not 2 |
| Labels changed in the verification pass | 5 of 48 | — |

<!-- MANUAL-SUMMARY:END -->

**Interpretation (single annotation process, no inter-annotator agreement):**
- 11 of the 36 top false positives (31%) are rated relevant, and E-ANNOT appears in 7 of the 12 failing queries. Many "failures" would then be partly label sparsity (average 2.4–3.0 gold documents per query, TEMPO Table 2) rather than ranking errors.
- **This would mean nDCG@10 on these qrels understates absolute quality. Comparisons between systems remain paired.**

## 5. Dataset artefacts

1. **Temporal sparsity.**
   - Only 22% of dev queries contain an explicit year.
   - `year_overlap` is non-zero on 3.3% of dev pairs.
   - The range features never fire.
   - The temporal features therefore cannot be tested on this split (A1, A10b and A13 are inconclusive).
2. **Label sparsity / E-ANNOT** (§4). With binary qrels and few gold documents, the measurement is noisy. MDE80 for Proposed (final) vs Dense-256 is 0.066 nDCG@10 (Phase 3).
3. **Same-thread documents (post-hoc observation, `errors/thread_docs.csv`).**
   - Document ids beginning with the query's thread id (`<thread>_…`) exist for **all 32 dev and 69/73 train queries**: 24,591 documents in dev, 52,901 in train.
   - **None is a gold document.**
   - They fill 44 (Dense-256) and 41 (Proposed (final)) of the 320 top-10 slots.
   - TEMPO §3.2 describes hard negatives built from GPT-4o-generated Google queries. It does not mention documents from the question's own thread.
   - Their origin is therefore unverified (**TODO(human)**: check the TEMPO repo or ask the organisers).
   - **Not used:** a rule such as "demote documents from the query's own thread" would exploit a dataset artefact. It was not applied to any reported system.
4. **Domain imbalance in difficulty.**
   - quant is much harder: Proposed (final) scores 0.132 vs 0.417 law and 0.363 workplace, and pool recall is 0.45.
   - The domain-macro metric weights quant equally, so first-stage recall on quant dominates the headline.
