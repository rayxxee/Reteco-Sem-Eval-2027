# Selection report: Proposed (final) — **DRAFT**

> **Draft, not frozen.** Missing candidate CV results: none. The selection is frozen only after C4/C5 exist and is shown to the user (checkpoint 4) before any dev run.

Rule: `outputs/a3/phase0/DEVIATIONS.md` CP2-1 (refined after C1–C3 train-CV, before cross-encoder scores and before any dev evaluation). Train data only: 73 queries, frozen folds, full official train qrels. No dev data was read.

Commit `367a094`, 2026-12-07T20:45:24+00:00.

## Candidates (seed-averaged corrected CV, macro nDCG@10)

| Candidate | CV (mean over seeds) | sample SD over seeds | seeds | min–max | Δ vs Dense-256 | quant | law | workplace | Config |
|---|---|---|---|---|---|---|---|---|---|
| C5 (dense/cross-encoder interpolation) | 0.2748 | 0.0000 | 1 | 0.2748–0.2748 | +0.0488 | 0.1657 | 0.2860 | 0.3729 | `{"alpha": 0.3, "ce_model": "minilm", "deterministic": true}` |
| C4 (S5 + cross-encoder features) | 0.2465 | 0.0175 | 5 | 0.2317–0.2661 | +0.0205 | 0.1341 | 0.2159 | 0.3897 | `{"ce_set": "minilm", "max_negatives": 25, "n_estimators": 50, "num_leaves": 15}` |
| C3 (dense/S5 interpolation) | 0.2295 | 0.0162 | 5 | 0.2044–0.2461 | +0.0034 | 0.1450 | 0.2240 | 0.3194 | `{"alpha": 0.3, "max_negatives": 50, "n_estimators": 100, "num_leaves": 31}` |
| C2 (LambdaRank, dense init_score) | 0.2238 | 0.0155 | 5 | 0.1980–0.2382 | -0.0023 | 0.1524 | 0.2109 | 0.3080 | `{"init_lambda": 5.0, "max_negatives": 25, "n_estimators": 50, "num_leaves": 15}` |
| C1 (S5 LambdaRank grid) | 0.2126 | 0.0094 | 5 | 0.2024–0.2234 | -0.0135 | 0.1320 | 0.2030 | 0.3026 | `{"max_negatives": 50, "n_estimators": 50, "num_leaves": 15}` |
| Dense-256 (frozen, reference) | 0.2261 | — | — | — | — | 0.1623 | 0.2322 | 0.2838 | A1 saved run |

Per-domain columns: per-domain CV = mean over folds of within-fold domain means (seed-averaged for candidates); the three values average exactly to the CV column.

## Paired comparisons (leader − simpler; 73 queries; 95% CI; 10,000 domain-stratified resamples)

| Leader | Simpler | Δ macro | 95% CI | Δ query-mean | CI includes 0 → |
|---|---|---|---|---|---|
| C5 | C1 | +0.0610 | [+0.0194, +0.1050] | +0.0611 | no: keep looking |
| C5 | C3 | +0.0435 | [+0.0065, +0.0821] | +0.0436 | no: keep looking |
| C5 | C2 | +0.0489 | [+0.0106, +0.0900] | +0.0491 | no: keep looking |

**Leader: C5. Selected: C5 (dense/cross-encoder interpolation)** (draft)

Configuration: `{"ce_model": "minilm", "alpha": 0.3, "deterministic": true, "source": "best config of outputs/a3/cv/cv_c5.csv"}`

## Selected/leader vs frozen Dense-256 (same folds, paired; informational)

| System | Δ macro vs dense | 95% CI |
|---|---|---|
| C5 | +0.0463 | [+0.0060, +0.0896] |

Whatever is selected, its dev result will be reported as-is, including if it loses to Dense-256.
