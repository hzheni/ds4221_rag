"""Chunk parsed recipes into the `chunks` table, under one or more chunking configs.

Usage:
  python chunk_documents.py                 # build both configs
  python chunk_documents.py --config section-v1

Configs (the two-configuration comparison the assignment asks for):
  section-v1   one chunk per recipe section (ingredients / each procedure part / notes ...).
               Long sections are split on line boundaries at MAX_WORDS.
  fixed120-v1  the whole recipe as one text, cut into windows of 120 words with 30 words overlap.
Every chunk starts with "<recipe title> - <heading>" so it still makes sense on its own.

chunk_id = <doc_id>|r<revision_id>|<config>|<ordinal>   (stable across runs; includes source version)
Re-running a config replaces that config's chunks. (If embeddings already exist for them, delete
those rows first: embeddings reference chunks.)
"""
import argparse
import json
import statistics
from pathlib import Path

import duckdb

DB_PATH = Path("data/rag.duckdb")
PARSED = Path("data/parsed/wikibooks")
MAX_WORDS = 150          # section-v1: split sections longer than this
WINDOW, OVERLAP = 120, 30  # fixed120-v1
CONFIGS = ["section-v1", "fixed120-v1"]
MODEL_LIMIT = 256        # all-MiniLM-L6-v2 truncates input beyond ~256 word pieces


def get_token_counter():
    """Real MiniLM tokenizer if available (needs internet once); else a rough words*1.4 estimate."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        return (lambda t: len(tok.encode(t, add_special_tokens=True))), "MiniLM tokenizer"
    except Exception as e:  # noqa: BLE001
        return (lambda t: int(len(t.split()) * 1.4)), f"estimate (words*1.4); tokenizer unavailable: {type(e).__name__}"


def split_lines(prefix, lines, max_words):
    """Greedy pack of lines into pieces under max_words; a single huge line stays whole."""
    pieces, cur, n = [], [], 0
    for ln in lines:
        w = len(ln.split())
        if cur and n + w > max_words:
            pieces.append(cur)
            cur, n = [], 0
        cur.append(ln)
        n += w
    if cur:
        pieces.append(cur)
    return pieces


def chunks_section(doc):
    out = []
    for s in doc["sections"]:
        head = s["heading"] if s["heading"] != "Introduction" else "Introduction"
        if s.get("subgroup"):
            head += f" ({s['subgroup']})"
        prefix = f"{doc['title']} - {head}"
        for piece in split_lines(prefix, s["text"].split("\n"), MAX_WORDS):
            out.append({"section_type": s["section_type"], "heading": head, "text": prefix + "\n" + "\n".join(piece)})
    return out


def chunks_fixed(doc):
    words = []
    for s in doc["sections"]:
        words += (f"{s['heading']}:" if s["heading"] != "Introduction" else "").split() + s["text"].split()
    prefix = doc["title"]
    out, step, i = [], WINDOW - OVERLAP, 0
    while i < len(words):
        win = words[i:i + WINDOW]
        out.append({"section_type": None, "heading": None, "text": prefix + "\n" + " ".join(win)})
        if i + WINDOW >= len(words):
            break
        i += step
    return out


BUILDERS = {"section-v1": chunks_section, "fixed120-v1": chunks_fixed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=CONFIGS, action="append")
    args = ap.parse_args()
    configs = args.config or CONFIGS

    count_tokens, how = get_token_counter()
    print(f"Token counter: {how}")
    con = duckdb.connect(str(DB_PATH))
    docs = [json.loads(f.read_text()) for f in sorted(PARSED.glob("*.json"))]

    for cfg in configs:
        rows = []
        for d in docs:
            for ordinal, c in enumerate(BUILDERS[cfg](d)):
                cid = f"{d['doc_id']}|r{d['revision_id']}|{cfg}|{ordinal:03d}"
                rows.append((cid, d["doc_id"], cfg, ordinal, c["section_type"], c["heading"], c["text"], count_tokens(c["text"])))
        con.execute("DELETE FROM chunks WHERE chunk_config = ?", [cfg])
        con.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        toks = [r[7] for r in rows]
        over = sum(t > MODEL_LIMIT for t in toks)
        print(f"\n{cfg}: {len(rows)} chunks from {len(docs)} recipes")
        print(f"  tokens per chunk: min {min(toks)}, median {int(statistics.median(toks))}, mean {int(statistics.mean(toks))}, max {max(toks)}")
        print(f"  over the {MODEL_LIMIT}-token model limit (would be truncated): {over} ({100 * over / len(rows):.1f}%)")
    con.close()


if __name__ == "__main__":
    main()
