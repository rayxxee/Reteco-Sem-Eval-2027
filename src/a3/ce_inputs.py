"""
src/a3/ce_inputs.py
Build the self-contained input bundle for the Colab cross-encoder scoring notebook
(colab/a3h_ce_scoring.ipynb; DEVIATIONS CP2-2), and verify the scores that come back.

    python -m src.a3.ce_inputs build      # -> data/processed/a3h/ce/ce_inputs.zip (+ manifest.json)
    python -m src.a3.ce_inputs verify     # checks data/processed/a3h/ce/ce_scores.parquet against the manifest

Pairs = every (query, doc) row of the A2 union pool (BM25@100 ∪ Dense@100), train AND dev.
The bundle carries NO relevance labels and no gold ids. Text definition = prior-team
src/a3/cross_encoder.py: HTML stripped, whitespace collapsed, first 4000 characters.

content_sha256 is a hash of the canonical content (pairs + texts), recomputed in the notebook
and stored in ce_scores_meta.json, so the scores can be tied to exactly these inputs.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

from src.a3.core import DATA, DOMAINS, PROC_A2, ROOT
from src.data_utils import load_corpus, load_queries_1a

CE_DIR = ROOT / "data" / "processed" / "a3h" / "ce"
BUNDLE = CE_DIR / "ce_inputs.zip"
MANIFEST = CE_DIR / "ce_inputs_manifest.json"
SCORES = CE_DIR / "ce_scores.parquet"
SCORES_META = CE_DIR / "ce_scores_meta.json"
COMMITTED = ROOT / "outputs" / "a3" / "ce" / "ce_inputs_manifest.json"
MAX_CHARS = 4000
MODELS = {"minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2", "bge": "BAAI/bge-reranker-base"}
_TAG = re.compile(r"<[^>]+>")


def clean_text(text: str, max_chars: int = MAX_CHARS) -> str:
    """Same as prior-team src/a3/cross_encoder.clean_text."""
    s = _TAG.sub(" ", text or "")
    return " ".join(s.split())[:max_chars]


def content_sha256(pairs: pd.DataFrame, queries: pd.DataFrame, docs: pd.DataFrame) -> str:
    """Canonical hash; the notebook implements the identical function."""
    h = hashlib.sha256()
    for r in pairs.sort_values(["split", "domain", "query_id", "doc_id"]).itertuples(index=False):
        h.update(f"P\t{r.split}\t{r.domain}\t{r.query_id}\t{r.doc_id}\n".encode("utf-8"))
    for r in queries.sort_values(["domain", "query_id"]).itertuples(index=False):
        h.update(f"Q\t{r.domain}\t{r.query_id}\t{r.text}\n".encode("utf-8"))
    for r in docs.sort_values(["domain", "doc_id"]).itertuples(index=False):
        h.update(f"D\t{r.domain}\t{r.doc_id}\t{r.text}\n".encode("utf-8"))
    return h.hexdigest()


def pool_pairs() -> pd.DataFrame:
    parts = []
    for split in ("train", "dev"):
        f = pd.read_parquet(PROC_A2 / f"features_{split}.parquet", columns=["domain", "query_id", "doc_id"])
        parts.append(f.astype(str).assign(split=split))
    p = pd.concat(parts, ignore_index=True)[["split", "domain", "query_id", "doc_id"]]
    assert not p.duplicated().any(), "duplicate pool rows"
    return p


def build() -> dict:
    CE_DIR.mkdir(parents=True, exist_ok=True)
    pairs = pool_pairs()
    q_rows, d_rows = [], []
    for dom in DOMAINS:
        need_q = set(pairs.loc[pairs.domain == dom, "query_id"])
        need_d = set(pairs.loc[pairs.domain == dom, "doc_id"])
        for split in ("train", "dev"):
            for q in load_queries_1a(DATA / dom, split):
                if str(q["id"]) in need_q:
                    q_rows.append({"domain": dom, "query_id": str(q["id"]), "split": split,
                                   "text": clean_text(q["query"])})
        ids, texts = load_corpus(DATA / dom)
        for did, t in zip(ids, texts):
            if did in need_d:
                d_rows.append({"domain": dom, "doc_id": str(did), "text": clean_text(t)})
    queries, docs = pd.DataFrame(q_rows), pd.DataFrame(d_rows)
    # every pair must have its texts
    qk = set(zip(queries.domain, queries.query_id))
    dk = set(zip(docs.domain, docs.doc_id))
    miss_q = [k for k in zip(pairs.domain, pairs.query_id) if k not in qk]
    miss_d = [k for k in zip(pairs.domain, pairs.doc_id) if k not in dk]
    assert not miss_q and not miss_d, f"missing texts: {len(miss_q)} queries, {len(miss_d)} docs"
    assert not docs.duplicated(["domain", "doc_id"]).any() and not queries.duplicated(["domain", "query_id"]).any()

    tmp = CE_DIR / "_bundle"
    tmp.mkdir(exist_ok=True)
    files = {"pairs.parquet": pairs, "queries.parquet": queries, "docs.parquet": docs}
    for n, df in files.items():
        df.to_parquet(tmp / n, index=False, compression="zstd")
    manifest = {
        "content_sha256": content_sha256(pairs, queries, docs),
        "n_pairs": {s: int((pairs.split == s).sum()) for s in ("train", "dev")},
        "n_queries": {s: int((queries.split == s).sum()) for s in ("train", "dev")},
        "n_docs": len(docs),
        "text": f"HTML tags stripped, whitespace collapsed, first {MAX_CHARS} characters (prior-team clean_text)",
        "models": MODELS, "max_length": 512, "truncation": "longest_first", "score": "raw logit (no activation)",
        "source": "A2 union pool data/processed/a2/features_{train,dev}.parquet; no labels included",
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with zipfile.ZipFile(BUNDLE, "w", compression=zipfile.ZIP_STORED) as z:  # parquet is already compressed
        for n in [*files, "manifest.json"]:
            z.write(tmp / n, arcname=n)
    for n in [*files, "manifest.json"]:
        (tmp / n).unlink()
    tmp.rmdir()
    manifest["bundle_sha256"] = hashlib.sha256(BUNDLE.read_bytes()).hexdigest()
    manifest["bundle_mb"] = round(BUNDLE.stat().st_size / 2**20, 2)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    COMMITTED.parent.mkdir(parents=True, exist_ok=True)          # committed copy: pre-registers the inputs
    COMMITTED.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify(path: Path = SCORES) -> pd.DataFrame:
    """Load the returned scores; raise unless they match the local manifest and cover every pool pair."""
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    meta = json.loads(SCORES_META.read_text(encoding="utf-8"))
    if meta.get("content_sha256") != man["content_sha256"]:
        raise ValueError("ce_scores were computed on different inputs (content_sha256 mismatch)")
    s = pd.read_parquet(path)
    s[["split", "domain", "query_id", "doc_id"]] = s[["split", "domain", "query_id", "doc_id"]].astype(str)
    pairs = pool_pairs()
    m = pairs.merge(s, on=["split", "domain", "query_id", "doc_id"], how="left", validate="one_to_one")
    for c in ("ce_minilm", "ce_bge"):
        if c not in m or m[c].isna().any():
            raise ValueError(f"{c}: missing scores for {int(m[c].isna().sum()) if c in m else len(m)} pairs")
    if len(s) != len(pairs):
        raise ValueError(f"score file has {len(s)} rows, pool has {len(pairs)}")
    return m


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        print(json.dumps(build(), indent=2))
    elif cmd == "verify":
        m = verify()
        meta = json.loads(SCORES_META.read_text(encoding="utf-8"))
        print(f"OK: {len(m)} pairs; models {meta.get('model_revisions')}; GPU {meta.get('gpu')}")
    else:
        sys.exit("usage: python -m src.a3.ce_inputs [build|verify]")
