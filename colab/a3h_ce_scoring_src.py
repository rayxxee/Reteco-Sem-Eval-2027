# Source of colab/a3h_ce_scoring.ipynb (cells separated by "# %%"); regenerate with
#   python colab/make_a3h_ce_notebook.py
# %% [markdown]
# # A3 (hybrid): cross-encoder scores for candidates C4 / C5
#
# Scores **every union-pool (query, document) pair** (train 13,882 + dev 6,150) with
# `cross-encoder/ms-marco-MiniLM-L-6-v2` and `BAAI/bge-reranker-base` on a Colab GPU.
#
# 1. *Runtime → Change runtime type → T4 GPU*.
# 2. *Runtime → Run all*. When asked, upload **`ce_inputs.zip`** (from `data/processed/a3h/ce/` in the repo;
#    or put it in Google Drive under `MyDrive/a3h/ce_inputs.zip`).
# 3. About 10–15 min on a T4. At the end **`ce_scores.zip`** downloads (also copied to `MyDrive/a3h/` if Drive is mounted).
# 4. Unzip it into `data/processed/a3h/ce/` in the repo and run `python -m src.a3.ce_inputs verify`.
#
# Nothing is installed: only the preinstalled `torch` and `transformers` are used. The input bundle
# contains no relevance labels. Scores are raw logits (no sigmoid), `max_length=512`, truncation `longest_first`.

# %%
import hashlib, json, os, platform, sys, time, zipfile
from datetime import datetime, timezone
import numpy as np, pandas as pd, torch, transformers
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from huggingface_hub import HfApi

assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU"
GPU = torch.cuda.get_device_name(0)
print(GPU, "| torch", torch.__version__, "| transformers", transformers.__version__)
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(False)

# %%
# Get the input bundle: Drive first (if mounted / present), else upload.
ZIP = "/content/ce_inputs.zip"
DRIVE = "/content/drive/MyDrive/a3h"
try:
    from google.colab import drive
    drive.mount("/content/drive")
    if os.path.exists(f"{DRIVE}/ce_inputs.zip"):
        import shutil; shutil.copy(f"{DRIVE}/ce_inputs.zip", ZIP)
except Exception as e:  # noqa: BLE001
    print("Drive not used:", e)
if not os.path.exists(ZIP):
    from google.colab import files
    up = files.upload()
    name = next(iter(up)); os.replace(name, ZIP)
bundle_sha = hashlib.sha256(open(ZIP, "rb").read()).hexdigest()
with zipfile.ZipFile(ZIP) as z:
    z.extractall("/content/ce_inputs")
man = json.load(open("/content/ce_inputs/manifest.json"))
pairs = pd.read_parquet("/content/ce_inputs/pairs.parquet")
queries = pd.read_parquet("/content/ce_inputs/queries.parquet")
docs = pd.read_parquet("/content/ce_inputs/docs.parquet")
print("bundle sha256", bundle_sha, "|", len(pairs), "pairs,", len(queries), "queries,", len(docs), "docs")

# %%
# Integrity: recompute the canonical content hash (identical to src/a3/ce_inputs.content_sha256).
def content_sha256(pairs, queries, docs):
    h = hashlib.sha256()
    for r in pairs.sort_values(["split", "domain", "query_id", "doc_id"]).itertuples(index=False):
        h.update(f"P\t{r.split}\t{r.domain}\t{r.query_id}\t{r.doc_id}\n".encode("utf-8"))
    for r in queries.sort_values(["domain", "query_id"]).itertuples(index=False):
        h.update(f"Q\t{r.domain}\t{r.query_id}\t{r.text}\n".encode("utf-8"))
    for r in docs.sort_values(["domain", "doc_id"]).itertuples(index=False):
        h.update(f"D\t{r.domain}\t{r.doc_id}\t{r.text}\n".encode("utf-8"))
    return h.hexdigest()

CONTENT = content_sha256(pairs, queries, docs)
assert CONTENT == man["content_sha256"], "input bundle corrupted / wrong file"
qtext = dict(zip(zip(queries.domain, queries.query_id), queries.text))
dtext = dict(zip(zip(docs.domain, docs.doc_id), docs.text))
Q = [qtext[(d, q)] for d, q in zip(pairs.domain, pairs.query_id)]
D = [dtext[(d, x)] for d, x in zip(pairs.domain, pairs.doc_id)]
print("content sha256 OK:", CONTENT)

# %%
MODELS = man["models"]            # {"minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2", "bge": "BAAI/bge-reranker-base"}
BATCH = {"minilm": 64, "bge": 32}
MAXLEN = man["max_length"]        # 512


def load(name):
    rev = HfApi().model_info(name).sha
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    mdl = AutoModelForSequenceClassification.from_pretrained(name, revision=rev).to("cuda").eval()
    assert mdl.config.num_labels == 1
    return tok, mdl, rev


@torch.inference_mode()
def score(tok, mdl, qs, ds, bs):
    # sort by length for speed; restore order at the end (fp32, no autocast)
    order = np.argsort([len(q) + len(d) for q, d in zip(qs, ds)], kind="stable")
    out = np.empty(len(qs), dtype=np.float32)
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        enc = tok([qs[j] for j in idx], [ds[j] for j in idx], padding=True, truncation="longest_first",
                  max_length=MAXLEN, return_tensors="pt").to("cuda")
        out[idx] = mdl(**enc).logits.view(-1).float().cpu().numpy()
    return out


scores, revs, timing = {}, {}, {}
for key, name in MODELS.items():
    tok, mdl, rev = load(name)
    revs[name] = rev
    _ = score(tok, mdl, Q[:64], D[:64], BATCH[key])          # warm-up
    torch.cuda.synchronize(); t0 = time.perf_counter()
    s = score(tok, mdl, Q, D, BATCH[key])
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    # determinism check: re-score 512 pairs
    s2 = score(tok, mdl, Q[:512], D[:512], BATCH[key])
    # per-query latency: score each of 20 dev queries' full pool as one request (batch = BATCH)
    dev = pairs[pairs.split == "dev"]
    lat = []
    for (dom, qid), g in list(dev.groupby(["domain", "query_id"]))[:20]:
        qs = [qtext[(dom, qid)]] * len(g); ds = [dtext[(dom, x)] for x in g.doc_id]
        torch.cuda.synchronize(); t1 = time.perf_counter()
        score(tok, mdl, qs, ds, BATCH[key]); torch.cuda.synchronize()
        lat.append((time.perf_counter() - t1) * 1000 / len(g))
    scores[f"ce_{key}"] = s
    timing[key] = {"total_s": round(dt, 2), "ms_per_pair": round(dt * 1000 / len(Q), 3),
                   "ms_per_pair_single_query_median": round(float(np.median(lat)), 3),
                   "batch_size": BATCH[key], "rescore_max_abs_diff": float(np.abs(s[:512] - s2).max())}
    print(key, rev[:10], timing[key])
    del mdl; torch.cuda.empty_cache()

# %%
out = pairs.copy()
for c, v in scores.items():
    out[c] = v
assert out[[*scores]].notna().all().all() and len(out) == sum(man["n_pairs"].values())
meta = {"content_sha256": CONTENT, "input_bundle_sha256": bundle_sha, "models": MODELS, "model_revisions": revs,
        "max_length": MAXLEN, "truncation": "longest_first", "dtype": "float32", "score": "raw logit",
        "gpu": GPU, "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "timing": timing,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
out.to_parquet("/content/ce_scores.parquet", index=False)
json.dump(meta, open("/content/ce_scores_meta.json", "w"), indent=2)
with zipfile.ZipFile("/content/ce_scores.zip", "w") as z:
    z.write("/content/ce_scores.parquet", "ce_scores.parquet")
    z.write("/content/ce_scores_meta.json", "ce_scores_meta.json")
print(json.dumps(meta, indent=2))
print(out.groupby("split")[[*scores]].describe().T)

# %%
if os.path.isdir("/content/drive/MyDrive"):
    os.makedirs(DRIVE, exist_ok=True)
    import shutil; shutil.copy("/content/ce_scores.zip", f"{DRIVE}/ce_scores.zip")
    print("copied to", f"{DRIVE}/ce_scores.zip")
from google.colab import files
files.download("/content/ce_scores.zip")
