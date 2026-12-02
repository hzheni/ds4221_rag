"""Create data/rag.duckdb from sql/schema.sql and load parsed recipes into `documents`.

Usage:  python load_documents.py
Safe to re-run: existing doc_ids are skipped (documents are written once, never rewritten).
"""
import json
from pathlib import Path

import duckdb

DB_PATH = Path("data/rag.duckdb")
SCHEMA = Path("sql/schema.sql")
PARSED = Path("data/parsed/wikibooks")


def main():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    con.execute(SCHEMA.read_text())

    rows = []
    for f in sorted(PARSED.glob("*.json")):
        d = json.loads(f.read_text())
        rows.append((
            d["doc_id"], d["source"], d["title"], d["url"], d["revision_id"], d["license"],
            d.get("servings"), d.get("yield"), d.get("time_text"), d.get("difficulty"),
            d.get("dietary_tags", []), d.get("cuisines", []), d.get("dessert_kinds", []),
            d.get("ingredient_tags", []), d.get("categories", []),
        ))

    before = con.execute("SELECT count(*) FROM documents").fetchone()[0]
    con.executemany(
        """INSERT OR IGNORE INTO documents
           (doc_id, source, title, url, revision_id, license, servings, yield_text, time_text,
            difficulty, dietary_tags, cuisines, dessert_kinds, ingredient_tags, categories)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    after = con.execute("SELECT count(*) FROM documents").fetchone()[0]
    print(f"Parsed files: {len(rows)} | documents before: {before}, after: {after}, added: {after - before}")

    print("\nDifficulty counts:")
    for diff, n in con.execute("SELECT coalesce(difficulty,'(none)'), count(*) FROM documents GROUP BY 1 ORDER BY 2 DESC").fetchall():
        print(f"  {n:4d}  {diff}")
    print("\nSample rows:")
    for r in con.execute("SELECT doc_id, title, difficulty, dietary_tags FROM documents ORDER BY random() LIMIT 5").fetchall():
        print("  ", r)
    con.close()


if __name__ == "__main__":
    main()
