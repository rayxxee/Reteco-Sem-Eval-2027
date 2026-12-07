# A3 Error Taxonomy (Defined Operational Rules Before Example Inspection)

This document defines the mutually exclusive primary error taxonomy and multi-label secondary flags applied to all dev queries with per-query `nDCG@10 < 0.1` for both `Proposed-A3 Full` and `Frozen Dense-512`. All rules below were fixed prior to inspecting dev query or document text.

---

## Operational Decision Tree (Assigned in Priority Order 1 -> 8)

Let $Q$ be a dev query with gold relevant set $G$ ($|G| \ge 1$), candidate pool $C$ (top-100 Dense-512), and top-10 ranked predictions $R_{10}$. A query fails if `nDCG@10 < 0.1`.

### Category 1: `pool_miss` (First-Stage Coverage Failure)
- **Operational rule:** `len(G & C) == 0` (zero gold documents appear anywhere in the top-100 candidate pool).
- **Interpretation:** Reranker cannot recover relevant documents never retrieved by Dense-512@100; false negative caused entirely by Stage 1 retrieval miss.

### Category 2: `temporal_mismatch` (Chronological / Period Inversion)
- **Operational rule:** At least one gold doc is in $C$ (`len(G & C) >= 1`), AND either:
  - Query contains an explicit temporal constraint/year (parsed by regex+spaCy or explicit 4-digit year), and at least one top-3 predicted non-gold doc has a year violating the query bound or shifted away (`tp_satisfies_bound == 0` or `min_year_distance >= 3`) while a gold doc in $C$ satisfies or sits closer to the query year (`min_year_distance_gold < min_year_distance_top3_non_gold`); OR
  - Query has an explicit year/range and the top-3 predicted non-gold documents share zero years with the query while the candidate gold doc shares an exact or closer year.

### Category 3: `formula_notation_failure` (Domain-Specific Symbolic / Quantitative Mismatch)
- **Operational rule:** `domain == "quant"`, gold doc(s) are in $C$ (`len(G & C) >= 1`), AND the query or gold doc contains dense mathematical notation / LaTeX symbols (`$`, `\frac`, `\sum`, `\int`, Greek/math operators, equations) or quantitative tickers/formulas, AND lexical overlap (`bm25_norm`, `jaccard_overlap`) between query and gold is very low (`tfidf_cosine < 0.08` and `jaccard_overlap < 0.08`).

### Category 4: `long_document_truncation` (Evidence Beyond 512-Token Window)
- **Operational rule:** Gold doc(s) are in $C$, at least one gold doc exceeds `len_doc > 512` whitespace words (~650+ subword tokens, truncated by Bi-Encoder and Cross-Encoder 512-token limit), AND `MaxP` (chunked scoring) ranks a gold doc strictly higher than `Dense-512` (`rank_maxp_best_gold < rank_dense512_best_gold` by at least 5 positions or into top-10).

### Category 5: `near_duplicate_ambiguity` (Revision / Thread Duplicate Confusion)
- **Operational rule:** Top-3 predicted non-gold docs contain an entry present in the domain `duplicate_map.json` (either a duplicate cluster sibling of a gold doc, or multiple near-duplicate Q&A/answer revisions in top-10 with high TF-IDF cosine `> 0.55` to gold text), causing relevant evidence to be displaced by duplicate/unlabeled variants.

### Category 6: `query_underspecification` (Short / Ambiguous Intent Without Discriminative Anchors)
- **Operational rule:** Query length `len_query <= 8` whitespace words AND contains neither explicit year tokens (`has_year_query == 0`) nor named temporal phrases (`tp_has_constraint == 0`), leading high-level topically similar non-gold documents to saturate top-10.

### Category 7: `partial_gold` (Partial Retrieval Below Threshold)
- **Operational rule:** Multiple gold documents exist (`|G| >= 2`) AND at least one gold doc appears in ranks `6..10` (`0 < nDCG@10 < 0.1`, e.g., 1 of many gold docs placed around rank 8–10) while earlier ranks `1..5` are occupied by non-gold distractors.

### Category 8: `lexical_semantic_gap` (Semantic Paraphrase / Ranking Calibration Miss)
- **Operational rule (catch-all):** At least one gold doc is inside candidate pool $C$ (`len(G & C) >= 1`, typically ranked `11..100`), no specific rule 2–7 triggers cleanly, and non-gold topically adjacent documents outrank the gold document due to semantic paraphrase gap or vocabulary mismatch.

---

## Error Perspective Breakdown
- **False Negatives (FN):** Gold documents ranked outside top-10 (`rank > 10` inside $C$, or absent from $C$ altogether). Every failure query with `nDCG@10 == 0.0` has 100% FN at `@10`.
- **False Positives (FP):** High-ranked non-gold documents occupying ranks `1..3` when `nDCG@10 < 0.1` (displacing relevant candidates).
