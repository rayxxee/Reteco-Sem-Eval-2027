# PROTOCOL_A3: pre-registration for the A3 dev evaluation

Status: **committed before any A3 dev evaluation.**
- **Selection frozen:** commit **`b7e9f0c5371946936ab22fba26ac58a9886df191`** (`outputs/a3/selection/selection_report.md`, `selection.json`).
- **This protocol:** committed in the next commit. Its hash is recorded in `outputs/a3/PROGRESS.md` and in the paper appendix.
- **Governing documents:** `A3_CLAUDE_CODE_PROMPT.md`, overridden where they differ by `A3_HYBRID_PLAN.md`, refined by `outputs/a3/phase0/DEVIATIONS.md` (P0-*, CP2-*).

## 1. Proposed (final)
**Proposed (final) = C5.** Score = 0.3 · minmax_q(Dense-256 score) + 0.7 · minmax_q(MiniLM cross-encoder logit).
- **Ranked set:** the A2 union pool, BM25@100 ∪ Dense@100. The top 100 are written.
- **Cross-encoder:** `cross-encoder/ms-marco-MiniLM-L-6-v2` @ `233902d2`, max_length 512.
- **Text:** HTML stripped, first 4,000 characters (DEVIATIONS CP2-2).
- **Scores:** from `data/processed/a3h/ce/ce_scores.parquet`. Content hash `655d4af2…`, T4.
- **Deterministic:** no training and no seed.

**Selection** (`selection_report.md`; rule DEVIATIONS CP2-1):
- C5 has the highest seed-averaged corrected train-CV: **0.2748**. C4 0.2465, C3 0.2295, C2 0.2238, C1 0.2126; Dense-256 0.2261.
- It clearly beats every simpler candidate (paired domain-stratified bootstrap CIs exclude 0).
- The user approved the selection on 2026-12-08.
- The name "Proposed (final)" refers to this system only.

## 2. Research questions and hypotheses (master prompt §3, plus H6 for the selected system)
- **RQ1 / H1 (candidate generation):** pool recall is the dominant factor. The BM25@50 pool cripples any reranker; union ≈ dense-only pool.
- **RQ2 / H2 (supervised reranking, 73 queries):** a feature-based LambdaRank does not reliably beat frozen dense. The gap shrinks with more training queries (A8). Anchoring to dense (C2, C3) removes most of the degradation.
- **RQ3 / H3 (temporal features):** no measurable effect, because the features are almost always inactive (coverage). An effect, if any, appears only on queries with a year (A13; descriptive).
- **RQ4 / H4 (context length):** more context helps only where gold documents are long (workplace), not macro-wide. *A 512-token / MaxP re-encode needs Colab and is TODO(human)*. Only the prior team's Dense-512 runs (re-scored) are available.
- **RQ5 (failure modes):** the dominant, quantifiable failure causes and how they differ by domain (Phase 5 taxonomy, written and committed before examples are inspected).
- **H6 (new, for Proposed (final)):** a pretrained cross-encoder signal, interpolated with dense, improves over frozen Dense-256 on dev. The train-CV estimate is +0.046 (paired CI [+0.006, +0.090]); the expected dev effect is positive but small relative to the 32-query uncertainty.

## 3. Dev evaluation: done once, reported as-is
Every system below is evaluated on the 32 dev queries (quant / law / workplace) with the official qrels, using the A2 evaluator.
- **Metrics:** nDCG@10 (official, domain-macro), R@10, MAP@10, MRR, and R@100.
- **Seeded systems:** seeds 42–46, reported as mean ± sample SD.
- **Deterministic systems:** run once and labelled "deterministic".
- **Corrected train-CV:** reported next to dev for the main systems.

| Group | System | Source / provenance |
|---|---|---|
| Proposed | **Proposed (final)** = C5 | this work, deterministic |
| Non-chosen candidates | C1 (50×15×50), C2, C3, C4 (configs in `selection.json` / `selection_report.md`) | this work; trained on all 73 train queries, 5 seeds |
| S1 | Random (corpus, 5 seeds); length priors shortest-first and longest-first | A2 `trivial_baselines.py` logic, re-run |
| S2 | BM25 (starter kit), TF-IDF | A1 saved runs (reproduced in Phase 0) |
| S3 | A2 pointwise LightGBM | A2 saved runs, 5 seeds |
| S4 | Dense-256 (frozen bge-small, A1) | A1 saved run |
| S4b | Dense-512 | Prior-team-A3 (re-scored); not regenerable locally |
| S5 | A2 LambdaRank (50 trees × 31 leaves × 50 negatives), as published | A2 saved runs, 5 seeds; also retrained in the A3 harness as the ablation reference |
| E1 | Zero-shot cross-encoder reranking of the Dense-256 top-100: MiniLM; BGE-reranker-base | this work, cached T4 scores (protocol extension, DEVIATIONS) |
| Prior team | BM25-Clean; CE-MiniLM@20 and CE-BGE@20 over Dense-512; FT-BGE (hard negatives); "Prior-team-A3 system" (= their "Proposed-A3 Full") | Prior-team-A3 (re-scored); *possibly dev-informed* where AUDIT X1–X5 applies; *not regenerable locally* |

## 4. Statistical tests (fixed now)
- **Unit:** per-query nDCG@10. A seeded system's per-query score is the mean over its 5 seeds. The per-seed signs are reported separately in the robustness matrix.
- **Statistic:** **domain-macro Δ** (mean Δ within each domain, then the unweighted mean). The query-mean Δ is also reported.
- **p-value:** paired two-sided sign-flip permutation test, 10,000 permutations, with the macro statistic.
- **CI:** 95% domain-stratified bootstrap, 10,000 resamples within domains.
- **Also reported:** W/T/L, with ties split into both-zero (joint failure) vs equal non-zero; a paired effect size (mean Δ / SD of Δ); and a bootstrap minimum detectable effect at n = 32.
- **Holm correction** within each family separately.

**Primary family (6 tests):**
1. Proposed (final) vs Dense-256
2. Proposed (final) vs S5
3. Proposed (final) vs S3
4. Proposed (final) vs BM25
5. Dense-256 vs BM25
6. Proposed (final) vs Dense-512

**Secondary family:**
- **Candidates:** Proposed (final) vs C1, C2, C3, C4.
- **E1:** Proposed (final) vs E1-MiniLM, E1-BGE.
- **Prior team:** Proposed (final) vs BM25-Clean, CE-MiniLM@20, CE-BGE@20, FT-BGE, Prior-team-A3 system.
- **Ablations of Proposed (final),** each vs Proposed (final):
  - P-CEonly (α = 0);
  - P-BGE (BGE instead of MiniLM, α = 0.3);
  - P-densepool (Dense@100 pool instead of union).
- **Ablations of the A2 design,** each vs S5 retrained in the A3 harness:
  - A1 no-temporal, A2 no-dense, A3 no-lexical, A4 pointwise objective, A5a BM25@50 pool, A5b Dense@100 pool;
  - A10a dense features only, A10b dense + temporal features;
  - A11 negatives per query ∈ {10, 25, 100, all}, each vs 50.

**Descriptive only (no tests):**
- A8 learning curve (25/50/75/100% of train queries × 3 subsamples × 5 seeds; dev and corrected train-CV);
- A12 hyperparameter grid heatmap;
- A13 year-subset (n = 7 dev queries);
- subgroups;
- the 6-domain prior-team study.

**Not run locally, TODO(human) (Colab):**
- A6 (512-token / MaxP features for the reranker);
- A7 (dense without query prefix, which needs re-encoding the queries with the model; torch is not installed).

The A2 values for A6/A7 are quoted from the A2 outputs and labelled as such.

## 5. Rules
- **No dev feedback:** nothing evaluated on dev changes Proposed (final), its configuration or the candidate set. Any post-hoc analysis is labelled post-hoc in DEVIATIONS.md.
- **Robustness:** a conclusion is called *robust* only if it holds on both dev and corrected train-CV.
- **Verdicts:** ablation verdicts use the master prompt's Phase 4 rules (consistent / weak / negative / inconclusive).
- **Source of numbers:** all paper and slide numbers come from `paper/results_macros.tex`, generated from the outputs.
