# Temporal Query Decomposition Coverage (Regex + spaCy `en_core_web_sm`)

| Split | Domain | Queries | Any Parseable Constraint | Hard Year Bound (range/before/after/during/year) | Breakdown |
|---|---|---:|---:|---:|---|
| train | quant | 24 | 21/24 (87.5%) | 6/24 (25.0%) | `{'relative_spacy': 12, 'during': 2, 'none': 3, 'explicit_year': 4, 'relative': 3}` |
| train | law | 24 | 21/24 (87.5%) | 9/24 (37.5%) | `{'none': 3, 'explicit_year': 6, 'relative': 4, 'relative_spacy': 8, 'during': 3}` |
| train | workplace | 25 | 25/25 (100.0%) | 4/25 (16.0%) | `{'relative_spacy': 19, 'relative': 2, 'during': 1, 'explicit_year': 2, 'decade': 1}` |
| **train** | **Total** | **73** | **67/73 (91.8%)** | **19/73 (26.0%)** | — |
| dev | quant | 10 | 7/10 (70.0%) | 2/10 (20.0%) | `{'relative': 2, 'relative_spacy': 3, 'none': 3, 'explicit_year': 2}` |
| dev | law | 11 | 5/11 (45.5%) | 2/11 (18.2%) | `{'none': 6, 'during': 1, 'relative_spacy': 2, 'explicit_year': 1, 'relative': 1}` |
| dev | workplace | 11 | 11/11 (100.0%) | 1/11 (9.1%) | `{'relative_spacy': 10, 'explicit_year': 1}` |
| **dev** | **Total** | **32** | **23/32 (71.9%)** | **5/32 (15.6%)** | — |
