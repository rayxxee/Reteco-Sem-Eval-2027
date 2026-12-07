# Cross-encoder scores on Colab (A3 hybrid, candidates C4/C5)

This step needs no local torch (DEVIATIONS CP2-2). About 10–15 minutes on a free T4.

## 1. Input (already built)
- File: `data/processed/a3h/ce/ce_inputs.zip`, 6.5 MB.
- Contents:
  - 20,032 (query, document) pairs from the A2 union pool: train 13,882, dev 6,150;
  - 105 query texts and 10,277 document texts.
- **It contains no labels or gold ids.**
- Text definition = prior-team `src/a3/cross_encoder.py`: HTML stripped, whitespace collapsed, first 4,000 characters.
- Rebuild with `python -m src.a3.ce_inputs build`.
- The canonical content hash is `655d4af2c598…` (`outputs/a3/ce/ce_inputs_manifest.json`, committed).

## 2. Run
1. Open `colab/a3h_ce_scoring.ipynb` in Colab (*File → Upload notebook*).
2. Choose *Runtime → Change runtime type → **T4 GPU***.
3. Choose *Runtime → Run all*.
   - Upload `ce_inputs.zip` when the upload box appears.
   - Or first put it at `MyDrive/a3h/ce_inputs.zip` in Google Drive. The notebook mounts Drive and takes the file from there; the scores are copied back to the same folder.

What the notebook does:
- **Checks the inputs:** it re-checks the content hash and stops if the file differs.
- **Pins the models:** `cross-encoder/ms-marco-MiniLM-L-6-v2` and `BAAI/bge-reranker-base` are pinned to their current Hub commits, and the commits are recorded.
- **Scores:** every pair is scored in fp32 with `max_length=512`, `longest_first` truncation, and raw logits (no sigmoid). Only the preinstalled `torch` and `transformers` are used.
- **Records diagnostics:**
  - a determinism re-score of 512 pairs;
  - the T4 latency (ms/pair overall, and per query for 20 dev queries scored one query at a time);
  - GPU and library versions.
- **Output:** `ce_scores.zip`, about 1 MB, containing `ce_scores.parquet` and `ce_scores_meta.json`. It downloads automatically.

## 3. Bring it back
```
# unzip into the repo
data/processed/a3h/ce/ce_scores.parquet
data/processed/a3h/ce/ce_scores_meta.json

.venv\Scripts\python.exe -m src.a3.ce_inputs verify
```
`verify` checks the content hash, that every pool pair has both scores, and the row count. Then Claude runs:
```
python -m src.a3.experiments --config configs/a3/hybrid/cv_c4.yaml   # ~20 min CPU, train only
python -m src.a3.experiments --config configs/a3/hybrid/cv_c5.yaml   # seconds
python -m src.a3.selection                                          # draft with C1-C5
python -m src.a3.selection --freeze                                 # only after you have seen the draft (checkpoint 4)
```
The dev rows are scored in the same pass but carry no labels. They are not used until the frozen system is evaluated on dev.
