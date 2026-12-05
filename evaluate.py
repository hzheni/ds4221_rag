"""Score the system on the eval_questions table: retrieval quality (recall@k, hit@k, MRR) and answer quality.

Usage:
  python evaluate.py                         # retrieval: every chunk config x index, k = 1, 3, 5, 10
  python evaluate.py --configs section-v1 --indexes hnsw numpy
  python evaluate.py --answers               # also generate + grade an answer for every question (slow: LLM calls)
  python evaluate.py --answers --limit 5     # quick try on the first 5 questions of each split
  python evaluate.py --agreement results/answers_<time>.csv   # after filling in human_score by hand

Retrieval metrics (document level, because relevance labels are recipes, not chunks):
  We fetch the top POOL chunks, keep the first chunk of each recipe, and get a ranked list of recipes.
  recall@k  share of the relevant recipes that appear in the top k recipes
  hit@k     1 if at least one relevant recipe is in the top k, else 0
  MRR       1 / rank of the first relevant recipe (0 if none in the pool), averaged over questions
  "No-answer" questions (empty relevant_doc_ids) are skipped here; they are scored in the answer step.
  Own and partner questions are reported side by side.

Answer quality (--answers): answer.py's RAG writes an answer, then an LLM judge grades it 0/1/2 with the rubric
below. Every row is written to results/answers_<time>.csv with an empty human_score column for spot checks.
The judge model defaults to the answer model; set JUDGE_MODEL in .env to use a different one.
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb

from build_index import DB_PATH, DEFAULT_MODEL
from search import Retriever

RESULTS = Path("results")
POOL = 50   # chunks fetched per query before collapsing to recipes
KS = [1, 3, 5, 10]

JUDGE_PROMPT = """You are grading an answer from a dessert recipe assistant. The assistant may only use the recipe excerpts it was given.

Rubric:
2 = correct: answers the question using the right recipe(s); facts (times, temperatures, ingredients) match the excerpts; nothing made up.
1 = partly correct: on the right track but misses key information, adds a wrong or unsupported detail, or mixes in an irrelevant recipe.
0 = wrong: incorrect, made up, ignores the question, or recommends recipes that do not fit.
Special case: if the expected recipes are "NONE", nothing in the collection answers the question. Then the answer scores 2 if it
says it could not find an answer (mentioning related recipes is fine), and 0 if it invents an answer.

Question: {question}

Expected recipes (written by a person who read the collection): {expected}

Excerpts the assistant was given:
{excerpts}

Assistant's answer:
{answer}

Reply with only a JSON object, for example {{"score": 1, "reason": "one short sentence"}}"""


# ---------------------------------------------------------------- data
def load_questions(con, limit=None):
    rows = con.execute("SELECT q_id, question, relevant_doc_ids, author, split FROM eval_questions ORDER BY split, q_id").fetchall()
    qs = [dict(zip(["q_id", "question", "relevant", "author", "split"], r)) for r in rows]
    if limit:
        qs = [q for s in ("own", "partner") for q in [x for x in qs if x["split"] == s][:limit]]
    return qs


def doc_titles(con):
    return {d: t.replace("Cookbook:", "") for d, t in con.execute("SELECT doc_id, title FROM documents").fetchall()}


# ---------------------------------------------------------------- retrieval metrics
def ranked_docs(retriever, qvec, chunk_doc):
    """Top POOL chunks -> recipes in rank order (first chunk of each recipe wins)."""
    docs = []
    for cid, _ in retriever.search(qvec, POOL):
        d = chunk_doc[cid]
        if d not in docs:
            docs.append(d)
    return docs


def retrieval_scores(docs, relevant):
    rel = set(relevant)
    first = next((i for i, d in enumerate(docs, 1) if d in rel), None)
    out = {"first_rank": first, "mrr": 1 / first if first else 0.0}
    for k in KS:
        top = set(docs[:k])
        out[f"recall@{k}"] = len(top & rel) / len(rel)
        out[f"hit@{k}"] = 1.0 if top & rel else 0.0
    return out


def run_retrieval(con, questions, configs, indexes, titles):
    from sentence_transformers import SentenceTransformer
    answerable = [q for q in questions if q["relevant"]]
    embedder = SentenceTransformer(DEFAULT_MODEL)
    qvecs = embedder.encode([q["question"] for q in answerable], normalize_embeddings=True)

    summary, per_q = [], []
    for cfg in configs:
        chunk_doc = dict(con.execute("SELECT chunk_id, doc_id FROM chunks WHERE chunk_config = ?", [cfg]).fetchall())
        for kind in indexes:
            try:
                r = Retriever(cfg, model=DEFAULT_MODEL, kind=kind)
            except Exception as e:  # noqa: BLE001  (index file missing, etc.)
                print(f"skip {cfg}/{kind}: {e}")
                continue
            t0 = time.perf_counter()
            results = [ranked_docs(r, v, chunk_doc) for v in qvecs]
            ms = (time.perf_counter() - t0) * 1000 / len(answerable)
            scores = [retrieval_scores(docs, q["relevant"]) for docs, q in zip(results, answerable)]
            for q, docs, s in zip(answerable, results, scores):
                per_q.append({"config": cfg, "index": kind, "q_id": q["q_id"], "split": q["split"], "question": q["question"],
                              "n_relevant": len(q["relevant"]), "first_rank": s["first_rank"] or "",
                              **{m: round(s[m], 3) for m in ["mrr", "recall@5", "hit@5"]},
                              "top5": " | ".join(titles[d] for d in docs[:5])})
            for split in ("own", "partner", "all"):
                sel = [s for s, q in zip(scores, answerable) if split == "all" or q["split"] == split]
                if not sel:
                    continue
                row = {"config": cfg, "index": kind, "split": split, "n": len(sel), "ms_per_query": round(ms, 2),
                       "mrr": round(statistics.mean(s["mrr"] for s in sel), 3)}
                for k in KS:
                    row[f"recall@{k}"] = round(statistics.mean(s[f"recall@{k}"] for s in sel), 3)
                    row[f"hit@{k}"] = round(statistics.mean(s[f"hit@{k}"] for s in sel), 3)
                summary.append(row)
            r.con.close()
    return summary, per_q


def print_summary(summary):
    cols = ["config", "index", "split", "n", "recall@1", "recall@5", "recall@10", "hit@5", "mrr", "ms_per_query"]
    print("\n" + "  ".join(f"{c:>12s}" for c in cols))
    for row in summary:
        print("  ".join(f"{str(row[c]):>12s}" for c in cols))


# ---------------------------------------------------------------- answer quality
NOT_FOUND = re.compile(r"couldn'?t find|could not find|can'?t find|cannot find|not (?:in|found in) the (?:recipe )?collection",
                       re.I)


def rule_score(relevant_titles, answer):
    """Checks a small judge model gets wrong, decided by rule instead (spotted in hand checks):
    saying "couldn't find" without naming any right recipe when the collection has one, or answering a
    question the collection has no answer to. "Couldn't find X, but recipe Y is close" with Y relevant
    is a fair answer (e.g. a famous chef's version), so that case goes to the judge."""
    has_answer = bool(relevant_titles)
    says_not_found = bool(NOT_FOUND.search(answer))
    names_relevant = any(t.lower() in answer.lower() for t in relevant_titles)
    if has_answer and says_not_found and not names_relevant:
        return 0, "rule: said it couldn't find an answer, but the collection has one"
    if not has_answer and not says_not_found:
        return 0, "rule: gave an answer to a question the collection cannot answer"
    return None


def grade(question, relevant, titles, sources, answer, base_url, model, api_key):
    """Rule check first, then the LLM judge. Returns (score, reason)."""
    ruled = rule_score([titles[d] for d in relevant], answer)
    if ruled:
        return ruled
    expected = "; ".join(titles[d] for d in relevant) if relevant else "NONE"
    return judge(question, expected, sources, answer, base_url, model, api_key)


def judge(question, expected, sources, answer, base_url, model, api_key):
    from answer import call_llm
    excerpts = "\n\n".join(f"[{n}] {s['title'].replace('Cookbook:', '')} - {s['heading'] or 'excerpt'}\n{s['text']}"
                           for n, s in enumerate(sources, 1))
    prompt = JUDGE_PROMPT.format(question=question, expected=expected, excerpts=excerpts, answer=answer)
    raw = call_llm([{"role": "user", "content": prompt}], base_url, model, api_key)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
        score = int(obj.get("score"))
        if score in (0, 1, 2):
            return score, str(obj.get("reason", "")).strip()
    except (ValueError, TypeError, json.JSONDecodeError):
        pass
    m = re.search(r"\b([012])\b", raw)   # fall back to the first 0/1/2 in the reply
    return (int(m.group(1)) if m else None), f"(unparsed judge reply) {raw[:200]}"


def run_answers(questions, titles, config, kind, k):
    from answer import RAG
    rag = RAG(config, kind=kind)
    judge_model = os.environ.get("JUDGE_MODEL", rag.llm)
    print(f"\nAnswering {len(questions)} questions with {rag.llm}; judging with {judge_model} ({config}/{kind}, k={k})")
    rows = []
    for i, q in enumerate(questions, 1):
        res = rag.answer(q["question"], k)
        expected = "; ".join(titles[d] for d in q["relevant"]) if q["relevant"] else "NONE"
        t0 = time.perf_counter()
        score, reason = grade(q["question"], q["relevant"], titles, res["sources"], res["answer"],
                              rag.base_url, judge_model, rag.api_key)
        cited = [d for d, _, _ in res["recipes"]]
        rel = set(q["relevant"])
        rows.append({
            "q_id": q["q_id"], "split": q["split"], "question": q["question"], "expected_recipes": expected,
            "answer": res["answer"], "cited_recipes": "; ".join(t for _, t, _ in res["recipes"]),
            # objective citation checks (blank for no-answer questions)
            "cites_relevant": (1 if rel & set(cited) else 0) if rel else "",
            "citation_precision": round(len(rel & set(cited)) / len(cited), 2) if rel and cited else "",
            "judge_score": score if score is not None else "", "judge_reason": reason, "human_score": "",
            "retrieved": " | ".join(f"{s['title'].replace('Cookbook:', '')} ({s['heading'] or '-'})" for s in res["sources"]),
            "answer_s": round(res["generate_s"], 1), "judge_s": round(time.perf_counter() - t0, 1),
        })
        print(f"  [{i}/{len(questions)}] {q['q_id']}: judge={score}  cited={rows[-1]['cites_relevant']}  ({rows[-1]['answer_s']}s)")
    return rows


def regrade(path, questions, titles, config, kind, k):
    """Re-grade the saved answers in an answers CSV (no new answers are generated). Retrieval is deterministic,
    so the judge sees the same excerpts the answer model saw. Keeps any human_score already filled in."""
    from answer import RAG
    rag = RAG(config, kind=kind)
    judge_model = os.environ.get("JUDGE_MODEL", rag.llm)
    by_id = {q["q_id"]: q for q in questions}
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    print(f"Re-grading {len(rows)} answers from {path} with {judge_model}")
    for i, r in enumerate(rows, 1):
        q = by_id[r["q_id"]]
        sources = rag.retrieve(q["question"], k)
        score, reason = grade(q["question"], q["relevant"], titles, sources, r["answer"], rag.base_url, judge_model, rag.api_key)
        r["judge_score"], r["judge_reason"] = (score if score is not None else ""), reason
        print(f"  [{i}/{len(rows)}] {r['q_id']}: judge={score}  {reason[:70]}")
    return rows


def answer_summary(rows):
    print("\nAnswer quality (judge score 0-2; share scored 2; cites a relevant recipe):")
    for split in ("own", "partner", "all"):
        sel = [r for r in rows if split == "all" or r["split"] == split]
        # float(): rows read back from a CSV hold strings
        scored = [float(r["judge_score"]) for r in sel if str(r["judge_score"]) != ""]
        cites = [float(r["cites_relevant"]) for r in sel if str(r["cites_relevant"]) != ""]
        if sel:
            print(f"  {split:8s} n={len(sel):3d}  mean={statistics.mean(scored) if scored else float('nan'):.2f}  "
                  f"fully correct={sum(s == 2 for s in scored) / max(len(scored), 1):.0%}  "
                  f"cites relevant={statistics.mean(cites) if cites else float('nan'):.0%}")


def agreement(path):
    """Compare judge_score with the human_score you filled in by hand."""
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["human_score"].strip() and r["judge_score"].strip()]
    if not rows:
        raise SystemExit(f"No rows with both human_score and judge_score in {path}")
    pairs = [(int(r["judge_score"]), int(r["human_score"])) for r in rows]
    exact = sum(j == h for j, h in pairs) / len(pairs)
    within1 = sum(abs(j - h) <= 1 for j, h in pairs) / len(pairs)
    print(f"{len(pairs)} hand-checked answers: judge agrees exactly {exact:.0%}, within 1 point {within1:.0%}")
    print(f"mean score  judge {statistics.mean(j for j, _ in pairs):.2f}  vs  human {statistics.mean(h for _, h in pairs):.2f}")
    for r in rows:
        if r["judge_score"] != r["human_score"]:
            print(f"  disagree {r['q_id']}: judge {r['judge_score']} vs human {r['human_score']}  - {r['question'][:70]}")


# ---------------------------------------------------------------- main
def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["section-v1", "fixed120-v1"])
    ap.add_argument("--indexes", nargs="+", default=["numpy", "flat", "hnsw", "ivf"])
    ap.add_argument("--answers", action="store_true", help="also generate and grade answers (LLM calls)")
    ap.add_argument("--answer-config", default="section-v1")
    ap.add_argument("--answer-index", default="hnsw")
    ap.add_argument("--k", type=int, default=5, help="chunks given to the LLM in the answer step")
    ap.add_argument("--limit", type=int, help="only the first N questions of each split")
    ap.add_argument("--agreement", metavar="CSV", help="report judge-vs-human agreement for a filled-in answers CSV")
    ap.add_argument("--regrade", metavar="CSV", help="re-grade the answers saved in an answers CSV, without regenerating")
    args = ap.parse_args()

    if args.agreement:
        agreement(args.agreement)
        return

    con = duckdb.connect(str(DB_PATH), read_only=True)
    questions = load_questions(con, args.limit)
    titles = doc_titles(con)
    if args.regrade:
        rows = regrade(args.regrade, questions, titles, args.answer_config, args.answer_index, args.k)
        answer_summary(rows)
        write_csv(Path(args.regrade).with_name(Path(args.regrade).stem + "_regraded.csv"), rows)
        return
    print(f"{len(questions)} questions ({sum(q['split'] == 'own' for q in questions)} own, "
          f"{sum(q['split'] == 'partner' for q in questions)} partner; "
          f"{sum(not q['relevant'] for q in questions)} no-answer)")

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    summary, per_q = run_retrieval(con, questions, args.configs, args.indexes, titles)
    print_summary(summary)
    write_csv(RESULTS / f"retrieval_summary_{stamp}.csv", summary)
    write_csv(RESULTS / f"retrieval_per_question_{stamp}.csv", per_q)

    if args.answers:
        rows = run_answers(questions, titles, args.answer_config, args.answer_index, args.k)
        answer_summary(rows)
        write_csv(RESULTS / f"answers_{stamp}.csv", rows)
        print("Spot-check: open that CSV, fill human_score (0/1/2) for ~10 rows, then run "
              f"python evaluate.py --agreement {RESULTS / f'answers_{stamp}.csv'}")


if __name__ == "__main__":
    main()
