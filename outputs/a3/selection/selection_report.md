# Selection report: Proposed (final) — **DRAFT**

> **Draft, not frozen.** Missing candidate CV results: C5, C4. The selection is frozen only after C4/C5 exist and is shown to the user (checkpoint 4) before any dev run.

Rule: `outputs/a3/phase0/DEVIATIONS.md` CP2-1 (refined after C1–C3 train-CV, before cross-encoder scores and before any dev evaluation). Train data only: 73 queries, frozen folds, full official train qrels. No dev data was read.

Commit `de4f69a`, 2026-12-07T20:08:13+00:00.

## Candidates (seed-averaged corrected CV, macro nDCG@10)

| Candidate | CV (mean over seeds) | sample SD over seeds | seeds | min–max | Δ vs Dense-256 | quant | law | workplace | Config |
|---|---|---|---|---|---|---|---|---|---|
| C3 (dense/S5 interpolation) | 0.2295 | 0.0162 | 5 | 0.2044–0.2461 | +0.0034 | 0.1508 | 0.2225 | 0.3194 | `{"alpha": 0.3, "max_negatives": 50, "n_estimators": 100, "num_leaves": 31}` |
| C2 (LambdaRank, dense init_score) | 0.2238 | 0.0155 | 5 | 0.1980–0.2382 | -0.0023 | 0.1585 | 0.2100 | 0.3080 | `{"init_lambda": 5.0, "max_negatives": 25, "n_estimators": 50, "num_leaves": 15}` |
| C1 (S5 LambdaRank grid) | 0.2126 | 0.0094 | 5 | 0.2024–0.2234 | -0.0135 | 0.1369 | 0.2007 | 0.3026 | `{"max_negatives": 50, "n_estimators": 50, "num_leaves": 15}` |
| Dense-256 (frozen, reference) | 0.2261 | — | — | — | — | 0.1691 | 0.2316 | 0.2838 | A1 saved run |

Per-domain columns are query means over the domain's train queries (out-of-fold, seed-averaged).

## Paired comparisons (leader − simpler; 73 queries; 95% CI; 10,000 domain-stratified resamples)

| Leader | Simpler | Δ macro | 95% CI | Δ query-mean | CI includes 0 → |
|---|---|---|---|---|---|
| C3 | C1 | +0.0175 | [+0.0013, +0.0349] | +0.0175 | no: keep looking |

**Leader: C3. Selected: C3 (dense/S5 interpolation)** (draft)

Configuration: `{"n_estimators": 100, "num_leaves": 31, "max_negatives": 50, "alpha": 0.3, "source": "best seed-42 config of outputs/a3/cv/cv_c3.csv"}`

## Selected/leader vs frozen Dense-256 (same folds, paired; informational)

| System | Δ macro vs dense | 95% CI |
|---|---|---|
| C3 | +0.0028 | [-0.0330, +0.0351] |

Whatever is selected, its dev result will be reported as-is, including if it loses to Dense-256.
