# RETECO Sub-track 1a — Checkpoint-Only Interactive Demo

Local FastAPI + LightGBM web application for inspecting `Proposed-A3 Full` (`outputs/a3/checkpoints/final_proposed_a3_seed42.txt`) vs. `Frozen Dense-512` across all 32 dev queries (`quant`, `law`, `workplace`).

## Key Features
- **Zero External Dependencies / APIs**: Loads only the saved LightGBM checkpoint (`final_proposed_a3_seed42.txt`) and the pre-packaged dev bundle (`demo/data/dev_demo_bundle.json`).
- **Live Model Inference & TreeSHAP Attributions**: Executes `booster.predict(X)` and `booster.predict(X, pred_contrib=True)` on demand, showing group-level SHAP contributions (`Cross-Encoder`, `Dense`, `Lexical`, `Temporal`).
- **Interactive What-If Group Toggles**: Disable any of the 5 feature groups live to observe real-time re-ranking shifts.
- **Curated Success & Failure Presets**:
  - Top Wins (`169903_1225`, `102830_840`, `70819_1086`)
  - Representative Error Taxonomy Failures (`74929_1079` pool_miss, `70097_1088` temporal_mismatch, `101678_842` partial_gold, `102419_841` lexical_semantic_gap)

## Launch Command

```powershell
py -3.12 demo/app.py
```

Open `http://127.0.0.1:8501` in your browser.
