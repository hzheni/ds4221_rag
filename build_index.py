"""Build FAISS indexes over the stored embeddings, and record each chunk's position in the index.

Usage:
  python build_index.py --config section-v1                # builds flat, hnsw, ivf
  python build_index.py --config section-v1 --kind hnsw

Index kinds (all use inner product on normalized vectors == cosine similarity):
  flat  exact search, every vector compared (FAISS's brute force; the accuracy ground truth)
  hnsw  approximate graph index (M=32, efConstruction=200); tune efSearch at query time
  ivf   approximate inverted-file index (nlist ~ sqrt(n)); tune nprobe at query time
Files are written to data/faiss/<config>__<model>__<kind>.faiss.
Position i in the index is the i-th chunk ordered by chunk_id; that order is saved in
embeddings.faiss_pos so a hit can be mapped back to a chunk and its recipe.
"""
import argparse
import math
import time
from pathlib import Path

import duckdb
import faiss
import numpy as np

DB_PATH = Path("data/rag.duckdb")
OUT_DIR = Path("data/faiss")
DEFAULT_MODEL = "all-MiniLM-L6-v2"
KINDS = ["flat", "hnsw", "ivf"]


def index_path(config, model, kind):
    return OUT_DIR / f"{config}__{model}__{kind}.faiss"


def load_vectors(con, config, model):
    rows = con.execute(
        """SELECT e.chunk_id, e.vector FROM embeddings e JOIN chunks c USING (chunk_id)
           WHERE c.chunk_config = ? AND e.model = ? ORDER BY e.chunk_id""", [config, model]).fetchall()
    ids = [r[0] for r in rows]
    mat = np.ascontiguousarray(np.array([r[1] for r in rows], dtype=np.float32))
    return ids, mat


def make_index(kind, dim, n):
    if kind == "flat":
        return faiss.IndexFlatIP(dim)
    if kind == "hnsw":
        idx = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = 200
        return idx
    if kind == "ivf":
        nlist = max(1, int(math.sqrt(n)))
        return faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, nlist, faiss.METRIC_INNER_PRODUCT)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--kind", choices=KINDS, action="append")
    args = ap.parse_args()

    con = duckdb.connect(str(DB_PATH))
    ids, mat = load_vectors(con, args.config, args.model)
    if not ids:
        raise SystemExit(f"No embeddings for config={args.config} model={args.model}. Run embed_chunks.py first.")
    n, dim = mat.shape
    print(f"{n} vectors, dim {dim}, config {args.config}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for kind in args.kind or KINDS:
        idx = make_index(kind, dim, n)
        t0 = time.perf_counter()
        if kind == "ivf":
            idx.train(mat)
        idx.add(mat)
        build_s = time.perf_counter() - t0
        path = index_path(args.config, args.model, kind)
        faiss.write_index(idx, str(path))
        print(f"  {kind:5s} built in {build_s * 1000:8.1f} ms  ->  {path} ({path.stat().st_size / 1e6:.1f} MB)")

    con.executemany("UPDATE embeddings SET faiss_pos = ? WHERE chunk_id = ? AND model = ?",
                    [(i, cid, args.model) for i, cid in enumerate(ids)])
    print(f"Recorded faiss_pos for {n} chunks.")
    con.close()


if __name__ == "__main__":
    main()
