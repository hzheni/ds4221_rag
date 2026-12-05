"""Answer a question with retrieved recipe chunks + an LLM, citing the recipes it used (the "G" in RAG).

Usage:
  python answer.py "how long do i bake chocolate chip cookies for"
  python answer.py "..." --k 8 --index flat --show-sources
  python answer.py "..." --dry-run        # print the prompt, do not call the LLM
  python answer.py                        # interactive mode for the demo: models load once, then ask away

LLM settings come from environment variables or a .env file in this folder (never commit .env):
  LLM_BASE_URL   OpenAI-compatible endpoint, e.g. the course endpoint, or http://localhost:11434/v1 for Ollama
  LLM_MODEL      model name the endpoint expects, e.g. llama3.2
  LLM_API_KEY    key for the endpoint (leave empty for a local Ollama)
Any server that speaks the OpenAI /chat/completions format works (course endpoint, Ollama, vLLM, LM Studio).
Retrieval is our own code (search.Retriever); only this generation step talks to an LLM.
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path

import requests

from build_index import DEFAULT_MODEL
from search import Retriever

DEFAULT_BASE_URL = "http://localhost:11434/v1"   # local Ollama
DEFAULT_LLM = "llama3.2"

SYSTEM_PROMPT = """You are a dessert recipe assistant. Answer the user's question using ONLY the numbered recipe excerpts provided.
Rules:
- After every fact, cite the excerpt it came from with its number in square brackets, like [1] or [2][4].
- Mention recipes by name so the user knows which recipe each fact comes from.
- If the excerpts do not contain the answer, say "I couldn't find that in the recipe collection." Then mention any
  closely related recipes from the excerpts, if there are any. Never make up recipes, amounts, times, or temperatures.
- Keep the answer short and practical: a few sentences or a short list.
Example of the expected format:
Bake the Oatmeal Cookies for 12 minutes [1]. The Lemon Bars need 25 minutes [3]."""


def load_env(path=Path(".env")):
    """Minimal .env reader (KEY=value lines) so we do not need an extra package. Real env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def build_messages(question, sources):
    """sources: list of chunk dicts from Retriever.fetch, in rank order. Numbered from 1."""
    blocks = []
    for n, s in enumerate(sources, 1):
        title = s["title"].replace("Cookbook:", "")
        section = s["heading"] or "recipe excerpt"
        blocks.append(f"[{n}] Recipe: {title} | Section: {section}\n{s['text']}")
    user = "Recipe excerpts:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def call_llm(messages, base_url, model, api_key, timeout=120):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    r = requests.post(f"{base_url.rstrip('/')}/chat/completions", headers=headers, timeout=timeout,
                      json={"model": model, "messages": messages, "temperature": 0})
    if r.status_code != 200:
        raise RuntimeError(f"LLM endpoint returned HTTP {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"].strip()


def cited_numbers(answer, n_sources):
    """Source numbers cited in the answer, in first-mention order. Handles [1], [2][4] and [1, 3]."""
    nums = []
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        for x in re.split(r"[,\s]+", group.strip()):
            if x.isdigit() and 1 <= int(x) <= n_sources and int(x) not in nums:
                nums.append(int(x))
    return nums


def mentioned_numbers(answer, sources):
    """Fallback for small models that name recipes but skip the [n] markers: sources whose recipe
    title appears in the answer text (case-insensitive), in rank order."""
    text = answer.lower()
    # whole-name match, so "Chocolate Chip Cookies I" does not match inside "Chocolate Chip Cookies II"
    return [n for n, s in enumerate(sources, 1)
            if re.search(r"(?<!\w)" + re.escape(s["title"].replace("Cookbook:", "").lower()) + r"(?!\w)", text)]


class RAG:
    """Loads the embedding model, index and LLM settings once; call .answer(question) many times."""

    def __init__(self, config="section-v1", kind="hnsw", embed_model=DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer
        load_env()
        self.base_url = os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)
        self.llm = os.environ.get("LLM_MODEL", DEFAULT_LLM)
        self.api_key = os.environ.get("LLM_API_KEY", "")
        self.retriever = Retriever(config, model=embed_model, kind=kind)
        self.embedder = SentenceTransformer(embed_model)

    def retrieve(self, question, k=5):
        qvec = self.embedder.encode([question], normalize_embeddings=True)[0]
        hits = self.retriever.search(qvec, k)
        sources = self.retriever.fetch([cid for cid, _ in hits])
        for s, (_, score) in zip(sources, hits):
            s["score"] = score
        return sources

    def answer(self, question, k=5, dry_run=False):
        """Returns a dict: question, answer, sources (all retrieved chunks), cited (chunks the answer cites),
        recipes (unique cited recipes as (doc_id, title, url)), and timings in seconds."""
        t0 = time.perf_counter()
        sources = self.retrieve(question, k)
        t1 = time.perf_counter()
        messages = build_messages(question, sources)
        if dry_run:
            text = "(dry run: LLM not called)"
        else:
            text = call_llm(messages, self.base_url, self.llm, self.api_key)
        t2 = time.perf_counter()

        nums = cited_numbers(text, len(sources)) or mentioned_numbers(text, sources)
        cited = [sources[n - 1] for n in nums]
        recipes, seen = [], set()
        for s in cited:
            if s["doc_id"] not in seen:
                seen.add(s["doc_id"])
                recipes.append((s["doc_id"], s["title"].replace("Cookbook:", ""), s["url"]))
        return {"question": question, "answer": text, "messages": messages, "sources": sources, "cited": cited,
                "recipes": recipes, "retrieve_s": t1 - t0, "generate_s": t2 - t1}


def print_result(res, show_sources=False, show_prompt=False):
    if show_prompt:
        for m in res["messages"]:
            print(f"--- {m['role']} ---\n{m['content']}\n")
    print(f"\nQ: {res['question']}\n")
    print(res["answer"])
    if res["recipes"]:
        print("\nRecipes used:")
        for doc_id, title, url in res["recipes"]:
            print(f"  - {title}  ({doc_id})  {url}")
    elif "dry run" not in res["answer"]:
        print("\n(The answer did not cite any of the retrieved recipes.)")
    if show_sources:
        print("\nRetrieved chunks:")
        for n, s in enumerate(res["sources"], 1):
            mark = "*" if s in res["cited"] else " "
            print(f" {mark}[{n}] {s['title'].replace('Cookbook:', '')} - {s['heading'] or 'window'}  score={s['score']:.3f}")
    print(f"\n(retrieval {res['retrieve_s'] * 1000:.0f} ms, generation {res['generate_s']:.1f} s)")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # recipe titles have accents; Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", help="leave out for interactive mode")
    ap.add_argument("--k", type=int, default=5, help="number of chunks to give the LLM")
    ap.add_argument("--config", default="section-v1")
    ap.add_argument("--index", default="hnsw", choices=["flat", "hnsw", "ivf", "numpy"])
    ap.add_argument("--show-sources", action="store_true", help="list every retrieved chunk (* = cited)")
    ap.add_argument("--dry-run", action="store_true", help="print the prompt instead of calling the LLM")
    args = ap.parse_args()

    rag = RAG(args.config, kind=args.index)
    print(f"[retrieval: {args.config}/{args.index}, k={args.k} | LLM: {rag.llm} at {rag.base_url}]")
    if args.question:
        print_result(rag.answer(args.question, args.k, args.dry_run), args.show_sources, args.dry_run)
        return
    print("Ask a dessert question (empty line to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        try:
            print_result(rag.answer(q, args.k, args.dry_run), args.show_sources, args.dry_run)
        except Exception as e:  # keep the demo alive if one call fails
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
