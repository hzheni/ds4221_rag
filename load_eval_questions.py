"""Load hand-written evaluation questions from CSV files into the `eval_questions` table.

Usage:
  python load_eval_questions.py                          # loads eval/questions_own.csv (+ eval/questions_partner.csv if present)
  python load_eval_questions.py eval/questions_own.csv   # one file

CSV columns: q_id, question, relevant_doc_ids, author, split
  relevant_doc_ids  one or more doc_ids separated by ';'   e.g. wikibooks:4696;wikibooks:51230
  split             'own' (our questions) or 'partner' (the partner team's questions)

relevant_doc_ids may be empty: that marks a "no-answer" question (nothing in the corpus answers it), which
tests whether the system admits it cannot find an answer. Leave those out of recall@k / MRR.
Every relevant_doc_id must already exist in `documents` (run load_documents.py first).
DuckDB cannot put a foreign key on a list column, so check_eval_questions() does that check here.
If any id is missing, nothing is written. Re-running replaces questions with the same q_id.
"""
import csv
import sys
from pathlib import Path

import duckdb

DB_PATH = Path("data/rag.duckdb")
SCHEMA = Path("sql/schema.sql")
DEFAULT_FILES = [Path("eval/questions_own.csv"), Path("eval/questions_partner.csv")]


def read_questions(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ids = [x.strip() for x in r["relevant_doc_ids"].split(";") if x.strip()]
            rows.append((r["q_id"].strip(), r["question"].strip(), ids, r["author"].strip(), r["split"].strip()))
    return rows


def check_eval_questions(con, rows):
    """Return a list of problems: missing doc_ids, bad split, duplicate q_ids."""
    known = {d for (d,) in con.execute("SELECT doc_id FROM documents").fetchall()}
    problems, seen = [], set()
    for q_id, _, ids, _, split in rows:
        if q_id in seen:
            problems.append(f"{q_id}: duplicate q_id")
        seen.add(q_id)
        if split not in ("own", "partner"):
            problems.append(f"{q_id}: split must be 'own' or 'partner', got {split!r}")
        problems += [f"{q_id}: {d} is not in documents" for d in ids if d not in known]
    return problems


def main():
    files = [Path(a) for a in sys.argv[1:]] or [p for p in DEFAULT_FILES if p.exists()]
    if not files:
        raise SystemExit("No question files found. Expected eval/questions_own.csv")

    con = duckdb.connect(str(DB_PATH))
    con.execute(SCHEMA.read_text())
    rows = [r for f in files for r in read_questions(f)]

    problems = check_eval_questions(con, rows)
    if problems:
        print("Not loading. Fix these first:")
        for p in problems:
            print("  ", p)
        raise SystemExit(1)

    con.execute("DELETE FROM eval_questions WHERE q_id IN (SELECT unnest(?))", [[r[0] for r in rows]])
    con.executemany("INSERT INTO eval_questions VALUES (?, ?, ?, ?, ?)", rows)
    print(f"Loaded {len(rows)} questions from {', '.join(map(str, files))}")
    no_answer = [r[0] for r in rows if not r[2]]
    if no_answer:
        print(f"  no-answer questions (nothing in the corpus answers them): {', '.join(no_answer)}")
    for split, n, n_labels in con.execute(
            "SELECT split, count(*), sum(len(relevant_doc_ids)) FROM eval_questions GROUP BY 1 ORDER BY 1").fetchall():
        print(f"  {split:8s} {n:3d} questions, {n_labels} relevant-recipe labels")
    con.close()


if __name__ == "__main__":
    main()
