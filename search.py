"""Command-line retrieval: ask a question, see the top-k chunks and the recipes they come from.

Usage:
  python search.py "which cookies use golden syrup?"
  python search.py "gluten free chocolate cake" --k 5 --config section-v1 --index hnsw
  python search.py "..." --index numpy        # brute-force numpy matrix product (baseline)
Backends: flat | hnsw | ivf (FAISS) or numpy (plain brute force over the vectors in the database).
"""
import argparse
from pathlib import Path

import duckdb
import faiss
import numpy as np

from build_index import DB_PATH, DEFAULT_MODEL, index_path, load_vectors


class Retriever:
    """Loads one chunk config + index once; call .search(vec, k) many times."""

    def __init__(self, config="section-v1", model=DEFAULT_MODEL, kind="hnsw", ef_search=64, nprobe=8):
        self.con = duckdb.connect(str(DB_PATH), read_only=True)
        self.config, self.model, self.kind = config, model, kind
        self.ids, self.mat = load_vectors(self.con, config, model)  # ordered like faiss positions
        if kind == "numpy":
            self.index = None
        else:
            self.index = faiss.read_index(str(index_path(config, model, kind)))
            if kind == "hnsw":
                self.index.hnsw.efSearch = ef_search
            if kind == "ivf":
                self.index.nprobe = nprobe

    def search(self, qvec, k=5):
        q = np.ascontiguousarray(qvec.reshape(1, -1), dtype=np.float32)
        if self.index is None:
            scores = (self.mat @ q[0])
            pos = np.argsort(-scores)[:k]
            sc = scores[pos]
        else:
            sc, pos = self.index.search(q, k)
            sc, pos = sc[0], pos[0]
        return [(self.ids[p], float(s)) for p, s in zip(pos, sc) if p >= 0]

    def fetch(self, chunk_ids):
        """chunk_id -> dict(title, url, heading, section_type, text), keeping the given order."""
        rows = self.con.execute(
            """SELECT c.chunk_id, d.title, d.url, d.doc_id, c.heading, c.section_type, c.text
               FROM chunks c JOIN documents d USING (doc_id) WHERE c.chunk_id IN (SELECT unnest(?))""",
            [chunk_ids]).fetchall()
        by = {r[0]: dict(zip(["chunk_id", "title", "url", "doc_id", "heading", "section_type", "text"], r)) for r in rows}
        return [by[c] for c in chunk_ids]


def embed_query(text, model_name=DEFAULT_MODEL):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name)
    return m.encode([text], normalize_embeddings=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--config", default="section-v1")
    ap.add_argument("--index", default="hnsw", choices=["flat", "hnsw", "ivf", "numpy"])
    args = ap.parse_args()

    r = Retriever(args.config, kind=args.index)
    hits = r.search(embed_query(args.query), args.k)
    print(f'\nQuery: "{args.query}"   [{args.config}, {args.index}, k={args.k}]\n')
    for rank, (h, (cid, score)) in enumerate(zip(r.fetch([c for c, _ in hits]), hits), 1):
        snippet = h["text"].replace("\n", " / ")
        print(f"{rank}. {h['title'].replace('Cookbook:', '')}  [{h['heading'] or 'whole-recipe window'}]  score={score:.3f}")
        print(f"   {snippet[:220]}{'...' if len(snippet) > 220 else ''}")
        print(f"   {h['url']}")


if __name__ == "__main__":
    main()
