# Colab A6 Notebook: BGE-small Encoding at Sequence Length 256 and 512

## Execution Status and Output Availability Notice

> [!WARNING]
> **Executed Notebook Outputs Unavailable**: The pre-computed embedding `.npy` files produced by the Colab run were transferred to `data/processed/a2/colab/` for downstream local CPU evaluation, but the executed Colab `.ipynb` notebook file containing inline cell output logs was not saved or preserved from the ephemeral Colab session. Therefore, inline cell execution outputs are not available in `colab/a6_encode_512.ipynb`. All downstream retrieval evaluation, scoring, significance testing, and tokenization analyses are executed and fully verifiable locally on CPU from the saved `.npy` arrays and raw corpus data. Any runtime and library version claims not backed by saved log files have been removed from the report.

## Purpose

Produces `.npy` embedding files for all three RETECO domains (`quant`, `law`, `workplace`)  
at **both** `max_seq_length=256` and `max_seq_length=512` for Ablation A6 of the  
SemEval-2027 Sub-track 1a assignment. All retrieval evaluation and scoring happens **locally**.

> [!NOTE]
> The notebook downloads only the three domain sub-folders from the **public** dataset  
> `DataScience-UIBK/RETECO-SemEval2027` — no Hugging Face token is required.  
> If you see a 401 Unauthorized error, the dataset owner may have enabled gating.  
> In that case, paste your HF read token into the `HF_TOKEN` variable in Cell 3.

---

## Step-by-Step Instructions

### 1. Upload the notebook to Google Colab

Go to [https://colab.research.google.com](https://colab.research.google.com), then:

- Click **File → Upload notebook**
- Select `colab/a6_encode_512.ipynb` from this project directory

### 2. Enable the T4 GPU

**Before running any cells:**

- Click **Runtime → Change runtime type**
- Set **Hardware accelerator** to **T4 GPU**
- Click **Save**

> [!IMPORTANT]
> The notebook checks for a GPU in Cell 1 and raises a `RuntimeError` with instructions  
> if no GPU is found. Do not skip this step — encoding 104,734 documents on CPU  
> would take several hours.

### 3. Run all cells

- Click **Runtime → Run all** (or press `Ctrl+F9`)
- The notebook will automatically:
  1. Verify GPU availability
  2. Install `sentence-transformers`, `huggingface_hub`, `numpy`, `tqdm`
  3. Download only `track1_tempo/{quant,law,workplace}` from HF
  4. Load `BAAI/bge-small-en-v1.5` in fp16 on CUDA
  5. Encode all documents at both seq-len 256 and 512
  6. Encode all queries (train + dev) in 4 variants (prefix/no-prefix × 256/512)
  7. Build chunked MaxP embeddings for documents > 256 tokens
  8. Run sanity checks and print overlap fractions
  9. Zip everything into `a6_embeddings.zip` and trigger a browser download

---

## Expected Total Runtime on T4 GPU

| Stage | quant | law | workplace | Total |
|---|---|---|---|---|
| Docs len256 | ~2 min | ~3 min | ~4 min | ~9 min |
| Docs len512 | ~3 min | ~4 min | ~5 min | ~12 min |
| Queries (all variants) | <1 min | <1 min | <1 min | ~2 min |
| Chunked MaxP | ~1 min | ~2 min | ~2 min | ~5 min |
| **Total** | | | | **~30 min** |

> [!TIP]
> Timing is printed per domain in Cell 8 (sanity check). Actual times depend on  
> current Colab T4 allocation and HF download speed.

---

## Output Files (inside `a6_embeddings.zip`)

### Document embeddings (float16)
| File | Shape | Description |
|---|---|---|
| `emb_docs_quant_len256.npy` | (25040, 384) | quant corpus, max_seq=256 |
| `emb_docs_quant_len512.npy` | (25040, 384) | quant corpus, max_seq=512 |
| `emb_docs_law_len256.npy` | (36110, 384) | law corpus, max_seq=256 |
| `emb_docs_law_len512.npy` | (36110, 384) | law corpus, max_seq=512 |
| `emb_docs_workplace_len256.npy` | (43584, 384) | workplace corpus, max_seq=256 |
| `emb_docs_workplace_len512.npy` | (43584, 384) | workplace corpus, max_seq=512 |
| `doc_ids_{domain}.json` | — | Document IDs in same order as npy rows |

### Query embeddings (float16, 4 variants per domain × split)
| File | Description |
|---|---|
| `emb_q_{dom}_{split}_prefix_len256.npy` | with BGE instruction prefix, max_seq=256 |
| `emb_q_{dom}_{split}_prefix_len512.npy` | with BGE instruction prefix, max_seq=512 |
| `emb_q_{dom}_{split}_noprefix_len256.npy` | no prefix, max_seq=256 |
| `emb_q_{dom}_{split}_noprefix_len512.npy` | no prefix, max_seq=512 |
| `query_ids_{dom}_{split}.json` | Query IDs in same order as npy rows |

`{dom}` ∈ {quant, law, workplace}, `{split}` ∈ {train, dev}

### Chunked MaxP files (for local max-over-chunks scoring)
| File | Description |
|---|---|
| `emb_chunks_{domain}.npy` | Chunk embeddings (N_chunks, 384) float16 |
| `chunk_to_doc_index_{domain}.npy` | int32 array: chunk index → original doc index |

---

## After Downloading: Local Setup

Place the zip in the project and unzip:

```powershell
# From project root
mkdir data\processed\a2\colab -Force
copy a6_embeddings.zip data\processed\a2\colab\
cd data\processed\a2\colab
Expand-Archive -Path a6_embeddings.zip -DestinationPath . -Force
```

The local ablation scripts (`src/a2/ablations.py`) will look for:
```
data/processed/a2/colab/emb_docs_{domain}_len512.npy
data/processed/a2/colab/doc_ids_{domain}.json
data/processed/a2/colab/emb_q_{domain}_{split}_prefix_len512.npy
data/processed/a2/colab/query_ids_{domain}_{split}.json
```

> [!NOTE]
> The 256-token files in `colab/` are for comparison only — your main pipeline  
> already uses cached embeddings in `data/processed/a2/` for the standard 256-token run.  
> Only the 512-token files are new and needed for A6.

---

## HF Token (if needed)

If the dataset becomes gated, you will see:

```
huggingface_hub.errors.HfHubHTTPError: 401 Client Error. ...
```

To fix:
1. Go to [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Create a **read** token
3. In Cell 3 of the notebook, change:
   ```python
   HF_TOKEN = None
   ```
   to:
   ```python
   HF_TOKEN = "hf_your_token_here"
   ```

Alternatively, run `!huggingface-cli login` in a new Colab cell before Cell 3.

---

## Expected Document Count Verification (Cell 3)

Cell 3 prints and asserts exact document counts:

```
quant     : 25,040 docs ✓ | 24 train queries | 10 dev queries
law       : 36,110 docs ✓ | 24 train queries | 11 dev queries
workplace : 43,584 docs ✓ | 25 train queries | 11 dev queries
```

If counts differ, the dataset version may have changed — check the HF dataset page.
