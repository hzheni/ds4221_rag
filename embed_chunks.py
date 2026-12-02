"""Embed chunks with a sentence-embedding model and store the vectors in the `embeddings` table.

Usage:
  python embed_chunks.py                          # all chunks, all configs
  python embed_chunks.py --config section-v1
  python embed_chunks.py --model all-MiniLM-L6-v2

Vectors are L2-normalized, so inner product == cosine similarity (what the FAISS index will use).
Chunks that already have an embedding for this model are skipped, so re-running is cheap.
"""
import argparse
import time
from pathlib import Path

import duckdb
import numpy as np

DB_PATH = Path("data/rag.duckdb")
DEFAULT_MODEL = "all-MiniLM-L6-v2"
BATCH = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--config", action="append", help="chunk_config to embed (repeatable); default all")
    args = ap.parse_args()

    con = duckdb.connect(str(DB_PATH))
    where, params = "", [args.model]
    if args.config:
        where = " AND c.chunk_config IN (" + ",".join("?" * len(args.config)) + ")"
        params += args.config
    todo = con.execute(
        f"""SELECT c.chunk_id, c.text FROM chunks c
            LEFT JOIN embeddings e ON e.chunk_id = c.chunk_id AND e.model = ?
            WHERE e.chunk_id IS NULL{where} ORDER BY c.chunk_id""", params).fetchall()
    print(f"{len(todo)} chunks to embed with {args.model}")
    if not todo:
        return

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model)
    dim = model.get_sentence_embedding_dimension()
    print(f"model loaded, dim={dim}, max_seq_length={model.max_seq_length}")

    t0 = time.time()
    for i in range(0, len(todo), BATCH * 8):
        part = todo[i:i + BATCH * 8]
        vecs = model.encode([t for _, t in part], batch_size=BATCH, normalize_embeddings=True,
                            show_progress_bar=False).astype(np.float32)
        con.executemany(
            "INSERT INTO embeddings (chunk_id, model, dim, vector, faiss_pos) VALUES (?, ?, ?, ?, NULL)",
            [(cid, args.model, dim, v.tolist()) for (cid, _), v in zip(part, vecs)])
        done = min(i + BATCH * 8, len(todo))
        print(f"  embedded {done}/{len(todo)}  ({done / (time.time() - t0):.0f} chunks/s)")
    n = con.execute("SELECT count(*) FROM embeddings WHERE model = ?", [args.model]).fetchone()[0]
    print(f"Done in {time.time() - t0:.0f}s. embeddings rows for {args.model}: {n}")
    con.close()


if __name__ == "__main__":
    main()
