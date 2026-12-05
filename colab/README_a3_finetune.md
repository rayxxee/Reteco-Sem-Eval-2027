# Colab A3 Notebook: Contrastive Temporal Fine-Tuning of `bge-small-en-v1.5`

## Purpose
Fine-tunes `BAAI/bge-small-en-v1.5` (`max_seq_length=512`) using `MultipleNegativesRankingLoss` on **TRAIN queries only** (`73` queries across `quant`, `law`, `workplace`) with:
1. **`hard_neg`**: Mined hard negatives from top-100 Dense-512 / BM25-Clean candidates prioritizing chronological conflicts (`|y_d - y_q| > 2`).
2. **`random_neg`**: Control run pairing identical `(Q, D+)` positives with uniformly sampled non-gold corpus documents.

Both variants run across **3 seeds (`42, 43, 44`)**. Dev qrels (`qrels_dev.txt`) are **never** accessed in the notebook.

---

## Step-by-Step Google Colab Instructions

1. **Upload Notebook**:
   - Open [https://colab.research.google.com](https://colab.research.google.com)
   - Click **File → Upload notebook** and select `colab/a3_finetune_bge.ipynb` (or run `colab/a3_finetune_bge.py` via Colab CLI).

2. **Enable T4 GPU**:
   - Click **Runtime → Change runtime type** → **T4 GPU** → **Save**.

3. **Run All Cells** (`Ctrl+F9`):
   - Cell 1 verifies CUDA / T4 GPU.
   - Cell 2 installs `sentence-transformers`, `huggingface_hub`, `scikit-learn`, `numpy`, `tqdm`.
   - Cell 3 downloads only `track1_tempo/{quant,law,workplace}` from `DataScience-UIBK/RETECO-SemEval2027`.
   - Cell 4 mines train-only hard negatives and random control triplets (strictly asserting zero dev qrel access).
   - Cell 5 fine-tunes `hard_neg` and `random_neg` for seeds `42, 43, 44` (`3` epochs, `lr=2e-5`, `batch_size=16`, fp16) and encodes corpus + train/dev queries into `data/processed/a2/colab/` layout.
   - Cell 6 packages everything into `a3_finetuned_embeddings.zip` and downloads it.

4. **Import & Evaluate Locally**:
   ```powershell
   mkdir data\processed\a3\colab -Force
   Expand-Archive -Path a3_finetuned_embeddings.zip -DestinationPath data\processed\a3\colab -Force
   py -3.12 src/a3/eval_finetuned_dense.py
   ```

---

## Expected Output Layout (`data/processed/a3/colab/`)

```text
data/processed/a3/colab/
├── train_meta.json
├── hard_neg_seed42/
│   ├── doc_ids_{quant,law,workplace}.json
│   ├── emb_docs_{quant,law,workplace}_len512.npy
│   ├── query_ids_{quant,law,workplace}_{train,dev}.json
│   └── emb_q_{quant,law,workplace}_{train,dev}_prefix_len512.npy
├── hard_neg_seed43/ ...
├── hard_neg_seed44/ ...
├── random_neg_seed42/ ...
├── random_neg_seed43/ ...
└── random_neg_seed44/ ...
```

## Estimated Runtime on Free T4 GPU
- Hard-negative mining (104,734 docs + BM25-Clean): ~10 min
- Fine-tuning (6 runs × ~15s each): ~2 min
- Re-encoding 104,734 docs × 6 runs (~6 min/run in fp16): ~36 min
- **Total**: **~45–50 min**
