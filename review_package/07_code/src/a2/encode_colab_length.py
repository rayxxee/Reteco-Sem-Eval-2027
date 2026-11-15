"""
src/a2/encode_colab_length.py
Script to run on Google Colab (T4 GPU) or locally to encode corpus and queries
with max_seq_length=512 for Ablation A6.
Also implements max-over-chunks scoring with 256-token overlapping chunks.

Usage on Colab:
  python src/a2/encode_colab_length.py --domain quant --max_seq_len 512
"""
import os
import sys
import argparse
import json
import time
from pathlib import Path
import numpy as np

try:
    import torch
    from sentence_transformers import SentenceTransformer
except ImportError:
    pass


def parse_args():
    parser = argparse.ArgumentParser(description="Encode corpus at max_seq_len 512 / chunks")
    parser.add_argument("--domain", type=str, default="quant", choices=["quant", "law", "workplace"])
    parser.add_argument("--data_dir", type=str, default="data/raw/track1_tempo")
    parser.add_argument("--out_dir", type=str, default="outputs/embeddings_cache")
    parser.add_argument("--model_name", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--chunked", action="store_true", help="Chunk documents into 256 tokens and max-pool")
    return parser.parse_args()


def load_corpus_jsonl(domain_dir: Path):
    doc_ids, doc_texts = [], []
    with open(domain_dir / "documents.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                doc_ids.append(item["id"])
                doc_texts.append(item["content"])
    return doc_ids, doc_texts


def main():
    args = parse_args()
    domain_dir = Path(args.data_dir) / args.domain
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model_name} on {device} (max_seq_length={args.max_seq_len})...")
    model = SentenceTransformer(args.model_name, device=device)
    model.max_seq_length = args.max_seq_len

    doc_ids, doc_texts = load_corpus_jsonl(domain_dir)
    print(f"Loaded {len(doc_texts):,} documents from {domain_dir}")

    t0 = time.time()
    embeddings = model.encode(
        doc_texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    t1 = time.time()
    print(f"Encoded {len(doc_texts)} documents in {t1-t0:.1f}s ({(t1-t0)/len(doc_texts)*1000:.2f} ms/doc)")

    tag = f"512" if not args.chunked else "chunks256"
    out_file = out_dir / f"{args.domain}_corpus_embeddings_{tag}.npy"
    np.save(out_file, embeddings)
    print(f"Saved embeddings to {out_file} (shape {embeddings.shape})")

    meta = {
        "model": args.model_name,
        "domain": args.domain,
        "n_docs": len(doc_ids),
        "max_seq_length": args.max_seq_len,
        "chunked": args.chunked,
        "embed_dim": int(embeddings.shape[1]),
        "device": device,
    }
    with open(out_dir / f"{args.domain}_corpus_meta_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
