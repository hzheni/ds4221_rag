# Dessert Recipe Assistant (DS 4221 RAG project)

Ask a question about desserts in plain English and get a short answer that names and links the recipes it used.

Example: *"How long do I bake chocolate chip cookies?"* → an answer with the bake time, citing the matching
recipes from the Wikibooks Cookbook.

It is a retrieval-augmented generation (RAG) system:

1. **Find**: the question is turned into a vector, and a FAISS index finds the most similar recipe pieces
   (551 dessert recipes from the Wikibooks Cookbook, stored in DuckDB).
2. **Write**: a language model writes an answer using only those pieces and cites them as [1], [2], ...

Team: Jessica Ni and Chelsea Yang.

---

## Quick start (if you already have the `data/` folder)

```bash
pip install -r requirements.txt
ollama pull llama3.2          # one time, see step 2 below
python answer.py              # ask questions; empty line to quit
```

If you do not have `data/`, follow all the steps below. The `data/` folder is not in git (it is large and
can be rebuilt).

---

## Step-by-step setup

All commands run from this folder.

### 1. Install Python packages

You need Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Mac / Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set up the language model

The answer step needs a language model that speaks the OpenAI chat format. No paid API is used.

**Free local model with Ollama**

1. Install Ollama from https://ollama.com and start it (it runs in the background).
2. Download the model once (about 2 GB):
   ```bash
   ollama pull llama3.2
   ```
3. Nothing else is needed. `answer.py` uses `http://localhost:11434/v1` and `llama3.2` by default.


### 3. Build the recipe database

Run these in order. Each one is safe to run again.

| # | Command | What it does | Time |
|---|---|---|---|
| a | `python fetch_wikibooks.py --max 2000` | Downloads the dessert recipe pages from the Wikibooks API into `data/raw/` | ~15 min |
| b | `python parse_wikibooks.py` | Splits each page into title, ingredients, steps and other sections (`data/parsed/`) | seconds |
| c | `python load_documents.py` | Creates `data/rag.duckdb` and fills the `documents` table | seconds |
| d | `python chunk_documents.py` | Cuts recipes into pieces two ways: by section (`section-v1`) and fixed 120-word windows (`fixed120-v1`) | seconds |
| e | `python embed_chunks.py` | Turns every piece into a vector with `all-MiniLM-L6-v2` (`embeddings` table) | ~2 min |
| f | `python build_index.py --config section-v1`<br>`python build_index.py --config fixed120-v1` | Builds the flat, HNSW and IVF FAISS indexes (`data/faiss/`) | seconds |
| g | `python load_eval_questions.py` | Loads our test questions from `eval/` into the `eval_questions` table | seconds |

Before step (a): Wikimedia asks every program that downloads from them to include contact details.
Open `fetch_wikibooks.py` and put **your own** email in the `User-Agent` line near the top.

### 4. Try it

Search only (no language model, shows the matching recipe pieces):

```bash
python search.py "which cookies use golden syrup?"
python search.py "gluten free chocolate cake" --k 5 --index flat
```

Full answer:

```bash
python answer.py "how long do i bake chocolate chip cookies for"
python answer.py "..." --show-sources     # also list the pieces it was given (* = cited)
python answer.py "..." --dry-run          # print the prompt only, no model call
python answer.py                          # demo mode: loads once, then ask question after question
```

Options for `search.py` and `answer.py`:
- `--config section-v1 | fixed120-v1` picks how the recipes were cut up.
- `--index hnsw | flat | ivf | numpy` picks the search method.
- `--k N` sets how many pieces to retrieve.

### 5. Evaluate

**Search quality and answer quality** ([evaluate.py](evaluate.py)):

```bash
python evaluate.py                    # search scores for every setup (~30 s)
python evaluate.py --answers          # also write and grade an answer for every question (~25 min)
python evaluate.py --answers --limit 5            # quick try
python evaluate.py --regrade results/answers_<time>.csv   # grade saved answers again
```

- Search scores: **recall@k** (share of the right recipes found in the top k), **hit@k** (at least one right
  recipe in the top k) and **MRR** (how high the first right recipe ranks). Our questions and the partner
  team's questions are reported side by side.
- Answer scores: an AI grader gives each answer 0 (wrong), 1 (partly right) or 2 (correct). A few fixed rules
  catch mistakes the small grader misses. To set a different grader model, add `JUDGE_MODEL=<name>` to `.env`.
- **Hand check:** open the answers CSV, type your own 0/1/2 in the `human_score` column for about 10 rows, then run
  ```bash
  python evaluate.py --agreement results/answers_<time>_regraded.csv
  ```
  It reports how often the AI grader agrees with you.

**Setup comparisons and speed** ([compare.py](compare.py)):

```bash
python compare.py                     # ~1 min
```

- It compares by-section vs fixed-size pieces, and numpy/flat (exact) vs HNSW/IVF (approximate) search.
- For each setup it measures build time, index size, questions per second, how much of the exact top 10 the
  fast search finds, and the test-question scores.
- It also tries a range of HNSW `efSearch` and IVF `nprobe` values and draws the speed-vs-accuracy chart.

All results are saved in [results/](results/) with a date-time stamp.

---

## Test questions

- [eval/questions_own.csv](eval/questions_own.csv): our 25 questions.
- [eval/questions_partner.csv](eval/questions_partner.csv): 10 questions from the partner team.

Columns: `q_id, question, relevant_doc_ids, author, split`. `relevant_doc_ids` lists the right recipes,
separated by `;`. An empty `relevant_doc_ids` marks a question the collection cannot answer; it tests whether
the system admits it does not know. Re-run `python load_eval_questions.py` after editing either file.

---

## Project layout

| File | Purpose |
|---|---|
| `fetch_wikibooks.py`, `parse_wikibooks.py` | Download and parse recipes |
| `sql/schema.sql` | The four tables: `documents`, `chunks`, `embeddings`, `eval_questions` |
| `load_documents.py`, `chunk_documents.py`, `embed_chunks.py` | Fill the database |
| `build_index.py`, `search.py` | FAISS indexes and the search code (`Retriever`) |
| `answer.py` | Answer writing with citations (`RAG` class, demo mode) |
| `load_eval_questions.py`, `eval/` | Test questions |
| `evaluate.py`, `compare.py` | Scoring, comparisons, speed tests |
| `results/` | Saved scores and the chart |
| `data/` (not in git) | Downloaded pages, `rag.duckdb`, FAISS index files |

## Troubleshooting

- **`UnicodeEncodeError` / `charmap` codec** (Windows): set `PYTHONUTF8=1` (step 1).
- **`LLM endpoint returned HTTP ...` or connection refused**: start Ollama, or check `.env`. Test it with `ollama run llama3.2 "hi"`.
- **`No embeddings for config=...`**: run steps 3d and 3e before building indexes.
- **Index file not found**: run step 3f for that config.

## Data and license

Recipes come from the [Wikibooks Cookbook](https://en.wikibooks.org/wiki/Cookbook:Table_of_Contents)
under CC BY-SA. Every answer links the source recipe pages.
