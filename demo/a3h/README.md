# A3 (hybrid) demo: Dense-256 vs S5 vs Proposed (final)

A Streamlit app over the RETECO 1a dev queries (quant, law, workplace). It is separate from the FastAPI demo of our earlier exploratory A3 iteration (A3-v0) in `demo/`, which is unchanged.

**Authors:** Eiman Zahra, Muhammad Rayyan, Sadia Ahmad, Ahsan Haieder Zaidi (SEECS, NUST, Islamabad).

**Test set:** the official RETECO test set (13 domains) is released in the evaluation phase, 10–31 January 2027. The demo shows dev queries only.

```bash
pip install -r demo/a3h/requirements.txt          # streamlit (and altair) only
streamlit run demo/a3h/app.py                      # opens http://localhost:8501
```

## Modes
- **Scripted mode (saved runs and cached cross-encoder scores), always available:** the app reads only `demo/a3h/data/bundle.json`, which holds:
  - the precomputed dev runs;
  - the cached cross-encoder scores (as the Proposed (final) decomposition);
  - the S5 features and exact TreeSHAP values.

  It needs no models, no corpus and no network. A banner states the mode.
- **Document snippets (optional):** if the RETECO corpus is at `data/raw/track1_tempo/<domain>/documents.jsonl`, snippets are shown. The corpus is not redistributed; `?snippets=0` hides them.
- **Custom queries:** live retrieval would need the dense and cross-encoder models (torch), which this build does not load. The app says so and shows the most similar dev query instead (word overlap).

## What it shows
- **Selection:** a domain and a dev query, or a *curated case* (3 successes or mixed cases, 3 failures, chosen from `outputs/a3/hybrid/error_analysis_a3h.md`).
- **Candidate pool:** size, sources (BM25@100 / Dense@100) and whether gold is in the pool (E-RECALL warning).
- **Comparison:** per-query nDCG@10 / R@10 / MRR for BM25, Dense-256, S5 and Proposed (final), and their top 10 side by side, with gold (★) and same-thread markers.
- **One document explained:**
  - its BM25 and dense ranks;
  - the Proposed (final) score split into the dense term and the cross-encoder term;
  - the 27 S5 features;
  - the exact TreeSHAP contributions of the seed-42 S5 model.

## Provenance and checks (`build_bundle.py`)
- **S5** is retrained at seed 42 in the A3 harness. The builder asserts that its per-query nDCG@10 equals the published A2 seed-42 run (max |Δ| = 0).
- **Proposed (final):** the builder asserts that the scores recomputed from the cached cross-encoder scores match `outputs/a3/dev/runs/proposed_final.trec` for every top-10 document.
- **Metrics** come from `outputs/a3/dev/per_query.csv`, the single dev evaluation.

**Rebuild:** `python demo/a3h/build_bundle.py`. It needs the local processed pools and runs.

**Screenshots** (`screenshots/`): start the app with `--server.port 8599 --theme.base light`, then run `python demo/a3h/screenshot.py`. It uses a locally installed Edge or Chrome through the DevTools protocol, with no Playwright download, and hides corpus snippets.

**Licences:** query text comes from Stack Exchange via TEMPO/RETECO (CC BY-SA 4.0). Documents are shown only from a local copy of the corpus.
