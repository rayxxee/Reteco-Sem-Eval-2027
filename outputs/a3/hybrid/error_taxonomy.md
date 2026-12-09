# Error taxonomy (A3 hybrid, Phase 5). Fixed before any example is inspected.

> First committed at `e042a7f`, by mistake over the prior-team file `outputs/a3/error_taxonomy.md`. That file was restored unchanged in the next commit, and this taxonomy moved here. The content is unchanged from `e042a7f`; no example had been inspected at either commit.

**Committed before** any per-query example, document text or false positive of the A3 dev runs was looked at. The definitions are operational: every automatic label is computed by `src/a3/error_analysis_a3h.py` from the saved runs and data. Thresholds are fixed here, from train data or a priori.

## Scope
- **Systems:**
  - Dense-256 (A1 saved run);
  - S5 (A2 LambdaRank, seeds 42–46);
  - Proposed (final), deterministic.
- **S5 voting rule:** a query gets a label for S5 if the label holds in **≥ 3 of 5 seeds**.
- **Queries:** the 32 dev queries.
- **Definitions:**
  - A query **fails** for a system if nDCG@10 = 0, i.e. no gold document in its top 10.
  - A query is **weak** if 0 < nDCG@10 < 0.5.
  - The categories below are assigned to failing queries. E-RECALL and E-RANK partition the failures. The other labels can co-occur, and a co-occurrence table is reported.
- **Candidate set:** the union pool (BM25@100 ∪ Dense@100) for S5 and Proposed (final); the Dense-256 top-100 for Dense-256.

## Automatic categories
| Label | Operational definition |
|---|---|
| **E-RECALL** | No gold document of the query is in the system's candidate set. |
| **E-RANK** | At least one gold document is in the candidate set, and the best gold rank is > 10. Sub-label **E-RANK-demoted** (S5 and Proposed only): Dense-256 had a gold document in its top 10 for this query, i.e. the reranker demoted it. |
| **E-NOTATION** | The query text matches the maths/LaTeX regex `\$[^$]+\$|\\(frac|sum|int|sqrt|mathbb|mathrm|sigma|alpha|beta|gamma|delta|mu|left|right|partial|cdot|times|le|ge)\b|\^\{|_\{`. |
| **E-VOCAB** | The maximum query–gold Jaccard (lower-cased `[A-Za-z0-9]+` tokens, the P0-5 tokenizer) is below **the median query–gold Jaccard over all train (query, gold) pairs**. The threshold is computed once from train and written to `error_thresholds.json`. |
| **E-TRUNC** | Some gold document is longer than **256 BGE subwords** (`BAAI/bge-small-en-v1.5` tokenizer, no special tokens) *and* that gold document is not in the Dense-256 top 10. |
| **E-TEMPORAL** | The query contains a year (`has_year_query`, i.e. the A2 regex `temporal_utils._YEAR_REGEX`, which matches 1000–2029; the earlier "1900–2099" was a wrong paraphrase of this regex, and the operative definition was always the A2 regex), and the system's top-ranked false positive contains at least one year, none of which is within ±1 of any query year. |
| **E-DUP** | A false positive in the system's top 10 has TF-IDF cosine > **0.9** with a gold document of the same query. TF-IDF is fitted on the domain corpus only (A2 `CorpusTFIDF`, 15,000 features). |

## Manual categories (annotated by Claude, needs human verification)
Applied to the failing queries of **Proposed (final)**, and to the queries where S5 < Dense-256 when an explanation needs them.

| Label | Criterion |
|---|---|
| **E-MULTIHOP** | Finding the gold document requires combining **≥ 2 distinct pieces of information** that no single surface cue gives: e.g. a rule plus a date to apply it to, a definition plus a computation, or two documents chained. It is judged from the query and the gold document only. Each query gets yes/no and a one-line reason. |
| **E-ANNOT** | Each of the **top-3 false positives** gets a 3-way rating: *relevant* (it answers the question as well as the gold), *partially* (it is on-topic and useful but incomplete), or *not*. Each rating has a one-line reason. The query is labelled E-ANNOT if any of its top-3 false positives is rated *relevant* (a possible missing judgment). |

**Rules for manual labels:**
- Ratings are made from trimmed texts (first ~1,500 characters).
- They are marked **"annotated by Claude, needs human verification"** in every table and in the paper.
- Manual labels never change any reported metric.

## Reporting
- **Counts** for each category × domain × system, as a table and a stacked bar figure.
- **Co-occurrence matrix** of the labels.
- **Regressions:** the queries where S5 < Dense-256 and where Proposed (final) < Dense-256.
  - For S5: per-query **TreeSHAP** (LightGBM `pred_contrib`, averaged over seeds) shows which features pushed the gold document down relative to the top false positive.
  - For Proposed (final): the score is exactly 0.3·dense_norm + 0.7·CE_norm, so the gold vs top-FP difference splits exactly into the dense and cross-encoder terms.
- **Representative examples:** 6–10 examples, successes and failures, with trimmed texts. The data is Stack Exchange, CC BY-SA, and is cited.
