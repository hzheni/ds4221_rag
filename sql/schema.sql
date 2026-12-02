-- Schema for the dessert-recipe RAG pipeline (DuckDB).
-- Run by load_documents.py, or by hand:  duckdb data/rag.duckdb < sql/schema.sql
-- Re-running is safe: every table is CREATE TABLE IF NOT EXISTS.

-- One row per source recipe. Written once at ingestion, never rewritten.
CREATE TABLE IF NOT EXISTS documents (
    doc_id        VARCHAR PRIMARY KEY,       -- 'wikibooks:<pageid>'
    source        VARCHAR NOT NULL,          -- 'wikibooks'
    title         VARCHAR NOT NULL,
    url           VARCHAR NOT NULL,          -- for citations / CC BY-SA attribution
    revision_id   BIGINT  NOT NULL,          -- source version, used in chunk_id
    license       VARCHAR NOT NULL,
    servings      VARCHAR,
    yield_text    VARCHAR,
    time_text     VARCHAR,
    difficulty    VARCHAR,
    dietary_tags  VARCHAR[],                 -- vegetarian / vegan / gluten-free ...
    cuisines      VARCHAR[],
    dessert_kinds VARCHAR[],                 -- cake, cookies, pie ...
    ingredient_tags VARCHAR[],
    categories    VARCHAR[],
    ingested_at   TIMESTAMP DEFAULT current_timestamp
);

-- Retrievable units. chunk_id is stable: doc + revision + chunking config + ordinal,
-- e.g. 'wikibooks:4696|r4540878|section-v1|003'. Several configs can live side by side.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      VARCHAR PRIMARY KEY,
    doc_id        VARCHAR NOT NULL REFERENCES documents (doc_id),
    chunk_config  VARCHAR NOT NULL,          -- e.g. 'section-v1', 'fixed400-v1'
    ordinal       INTEGER NOT NULL,          -- position within the document
    section_type  VARCHAR,                   -- ingredients / procedure / notes / ...
    heading       VARCHAR,
    text          VARCHAR NOT NULL,
    n_tokens      INTEGER
);

-- One row per (chunk, embedding model). The vector is kept so the FAISS index can be
-- rebuilt without re-embedding; faiss_pos is the chunk's row in that index.
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id      VARCHAR NOT NULL REFERENCES chunks (chunk_id),
    model         VARCHAR NOT NULL,          -- e.g. 'all-MiniLM-L6-v2'
    dim           INTEGER NOT NULL,
    vector        FLOAT[] NOT NULL,
    faiss_pos     INTEGER,
    PRIMARY KEY (chunk_id, model)
);

-- Human-written questions. Labeled at the DOCUMENT level so re-chunking never breaks a label.
-- (DuckDB cannot enforce a foreign key on a list; check_eval_questions() in the loader does.)
CREATE TABLE IF NOT EXISTS eval_questions (
    q_id             VARCHAR PRIMARY KEY,
    question         VARCHAR NOT NULL,
    relevant_doc_ids VARCHAR[] NOT NULL,
    author           VARCHAR NOT NULL,       -- team member who read the recipe
    split            VARCHAR NOT NULL CHECK (split IN ('own', 'partner'))
);
