"""Step 5: compare setups and measure speed. Writes CSVs and a chart to results/.

Usage:
  python compare.py                     # everything (about 1-2 minutes)
  python compare.py --repeats 10        # more timing repeats = steadier speed numbers
  python compare.py --configs section-v1

What it measures, for each chunk config (section-v1 = by-section pieces, fixed120-v1 = fixed-size pieces):

1. Setups table (compare_setups_<time>.csv), one row per config x search method:
     numpy  plain brute force (matrix product + sort), our baseline
     flat   FAISS exact search (also checks every vector)
     hnsw   FAISS approximate graph search  (efSearch=64, the setting the app uses)
     ivf    FAISS approximate cluster search (nprobe=8, the setting the app uses)
   Columns: build time (median of --build-repeats, nothing is written to disk), index size,
   queries per second (QPS, median of --repeats passes), share of the exact top-10 the method finds (recall_vs_exact@10),
   and the eval-question scores from evaluate.py (recall@5, hit@5, MRR; own vs partner hit@5).

2. Speed-vs-accuracy sweep (compare_sweep_<time>.csv + speed_vs_accuracy_<time>.png):
     hnsw with efSearch = how many graph neighbours it looks at   (higher = slower, more accurate)
     ivf  with nprobe   = how many clusters it searches           (higher = slower, more accurate)
   For each setting: QPS, recall_vs_exact@10, chunk_hit@5 (a right recipe is among the 5 pieces the
   answer writer gets) and MRR. FAISS always looks at at least k candidates, so efSearch below k acts like k.

Speed queries: the 35 eval questions plus "How do I make <recipe>?" for every recipe (586 queries), so the
timings and recall_vs_exact are averaged over many queries. Scores against hand labels use only the eval
questions. Searches run one query at a time on one CPU thread, the way the app uses them. The time to turn
the question into a vector (the embedding model) is measured separately because it is the same for every method.
"""
import argparse
import statistics
import sys
import time
from datetime import datetime

import duckdb
import faiss
import numpy as np

from build_index import DB_PATH, DEFAULT_MODEL, load_vectors, make_index
from evaluate import RESULTS, load_questions, ranked_docs, retrieval_scores, write_csv
from search import Retriever

METHODS = ["numpy", "flat", "hnsw", "ivf"]
EF_VALUES = [10, 16, 24, 32, 48, 64, 128, 256]
NPROBE_VALUES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
K_EXACT = 10


# ---------------------------------------------------------------- helpers
def build_times(mat, repeats):
    """Median build time (ms) and size (MB) per FAISS index kind, built in memory."""
    n, dim = mat.shape
    out = {"numpy": (0.0, mat.nbytes / 1e6)}   # brute force has nothing to build
    for kind in ("flat", "hnsw", "ivf"):
        times = []
        for _ in range(repeats):
            idx = make_index(kind, dim, n)
            t0 = time.perf_counter()
            if kind == "ivf":
                idx.train(mat)
            idx.add(mat)
            times.append((time.perf_counter() - t0) * 1000)
        out[kind] = (statistics.median(times), faiss.serialize_index(idx).nbytes / 1e6)
    return out


def timed_search(r, qvecs, k, repeats):
    """Search every query one at a time, `repeats` passes after one warm-up pass.
    Returns (results, queries per second of the median pass); the median ignores passes slowed by other programs."""
    res = [r.search(q, k) for q in qvecs]   # warm-up pass
    passes = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for q in qvecs:
            r.search(q, k)
        passes.append(time.perf_counter() - t0)
    return res, len(qvecs) / statistics.median(passes)


def recall_vs_exact(results, exact):
    return statistics.mean(len({c for c, _ in got} & truth) / len(truth) for got, truth in zip(results, exact))


def eval_scores(r, evecs, answerable, chunk_doc):
    """evaluate.py's document-level scores on the hand-labelled questions, plus chunk_hit@5."""
    scores = [retrieval_scores(ranked_docs(r, v, chunk_doc), q["relevant"]) for v, q in zip(evecs, answerable)]
    hit5 = [1.0 if {chunk_doc[c] for c, _ in r.search(v, 5)} & set(q["relevant"]) else 0.0
            for v, q in zip(evecs, answerable)]

    def mean(metric, split="all"):
        sel = [s[metric] for s, q in zip(scores, answerable) if split == "all" or q["split"] == split]
        return round(statistics.mean(sel), 3)

    return {"recall@5": mean("recall@5"), "hit@5": mean("hit@5"), "mrr": mean("mrr"),
            "hit@5_own": mean("hit@5", "own"), "hit@5_partner": mean("hit@5", "partner"),
            "chunk_hit@5": round(statistics.mean(hit5), 3)}


def embed_ms(embedder, texts, n=50):
    embedder.encode([texts[0]])   # warm-up
    t0 = time.perf_counter()
    for t in texts[:n]:
        embedder.encode([t], normalize_embeddings=True)
    return (time.perf_counter() - t0) * 1000 / min(n, len(texts))


# ---------------------------------------------------------------- chart
def plot_sweep(sweep, path):
    """Recall vs speed, one panel per chunk config. Up and to the right is better."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#0b0b0b", "#52514e", "#e4e3df"
    colors = {"hnsw": "#2a78d6", "ivf": "#eb6834", "flat": "#52514e"}
    names = {"hnsw": "HNSW (vary efSearch)", "ivf": "IVF (vary nprobe)", "flat": "Exact search (FAISS flat)"}
    configs = list(dict.fromkeys(r["config"] for r in sweep))
    fig, axes = plt.subplots(1, len(configs), figsize=(5.2 * len(configs), 4.2), sharey=True, squeeze=False)
    for ax, cfg in zip(axes[0], configs):
        rows = [r for r in sweep if r["config"] == cfg]
        for method in ("ivf", "hnsw"):
            pts = sorted((r for r in rows if r["method"] == method), key=lambda r: r["qps"])
            xs, ys = [p["qps"] for p in pts], [p["recall_vs_exact@10"] for p in pts]
            ax.plot(xs, ys, color=colors[method], lw=2, marker="o", ms=6, mec="white", mew=1.5, label=names[method])
            # label only the two ends of each curve: slow end (pts[0]) and fast end (pts[-1])
            slow_xy, slow_ha = ((0, 9), "center") if method == "ivf" else ((4, -13), "left")
            fast_xy = (0, 9) if method == "hnsw" else (-9, 0)
            for p, xy, ha in ((pts[0], slow_xy, slow_ha), (pts[-1], fast_xy, "center" if method == "hnsw" else "right")):
                va = "top" if xy[1] < 0 else "bottom" if xy[1] > 0 else "center"
                ax.annotate(f"{p['param']}={p['value']}", (p["qps"], p["recall_vs_exact@10"]), fontsize=8,
                            color=ink2, xytext=xy, textcoords="offset points", ha=ha, va=va)
        flat = next(r for r in rows if r["method"] == "flat")
        ax.plot([flat["qps"]], [1.0], marker="s", ms=8, color=colors["flat"], mec="white", mew=1.5, ls="",
                label=names["flat"])
        ax.set_xscale("log")
        ax.set_ylim(min(r["recall_vs_exact@10"] for r in sweep) - 0.04, 1.04)
        ax.set_title({"section-v1": "By-section pieces", "fixed120-v1": "Fixed-size pieces"}.get(cfg, cfg),
                     color=ink, fontsize=11, loc="left")
        ax.set_xlabel("Queries per second (log scale)", color=ink2, fontsize=9)
        ax.grid(True, color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=ink2, labelsize=8)
    axes[0][0].set_ylabel("Share of exact top-10 found", color=ink2, fontsize=9)
    axes[0][0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Speed vs accuracy of approximate search", x=0.02, ha="left", color=ink, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    print(f"wrote {path}")


# ---------------------------------------------------------------- main
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["section-v1", "fixed120-v1"])
    ap.add_argument("--repeats", type=int, default=7, help="timed passes over all queries (median is used)")
    ap.add_argument("--build-repeats", type=int, default=3)
    args = ap.parse_args()

    faiss.omp_set_num_threads(1)   # one query at a time on one thread, like the app
    from sentence_transformers import SentenceTransformer
    con = duckdb.connect(str(DB_PATH), read_only=True)
    questions = load_questions(con)
    answerable = [q for q in questions if q["relevant"]]
    titles = [t.replace("Cookbook:", "") for (t,) in con.execute("SELECT title FROM documents ORDER BY doc_id").fetchall()]
    texts = [q["question"] for q in questions] + [f"How do I make {t}?" for t in titles]

    embedder = SentenceTransformer(DEFAULT_MODEL)
    qvecs = embedder.encode(texts, normalize_embeddings=True)
    evecs = embedder.encode([q["question"] for q in answerable], normalize_embeddings=True)
    emb_ms = embed_ms(embedder, texts)
    print(f"{len(texts)} speed queries, {len(answerable)} labelled questions. "
          f"Turning one question into a vector takes {emb_ms:.1f} ms (same for every method).")

    setups, sweep = [], []
    for cfg in args.configs:
        chunk_doc = dict(con.execute("SELECT chunk_id, doc_id FROM chunks WHERE chunk_config = ?", [cfg]).fetchall())
        _, mat = load_vectors(con, cfg, DEFAULT_MODEL)
        print(f"\n== {cfg}: {mat.shape[0]} pieces ==")
        builds = build_times(mat, args.build_repeats)

        exact_r = Retriever(cfg, kind="flat")
        exact = [{c for c, _ in res} for res in (exact_r.search(q, K_EXACT) for q in qvecs)]

        retrievers = {}
        for method in METHODS:
            r = exact_r if method == "flat" else Retriever(cfg, kind=method)
            retrievers[method] = r
            res, qps = timed_search(r, qvecs, K_EXACT, args.repeats)
            row = {"config": cfg, "method": method,
                   "setting": {"hnsw": "efSearch=64", "ivf": "nprobe=8"}.get(method, "exact"),
                   "build_ms": round(builds[method][0], 1), "size_mb": round(builds[method][1], 2),
                   "qps": round(qps), "ms_per_query": round(1000 / qps, 3),
                   "recall_vs_exact@10": round(recall_vs_exact(res, exact), 3),
                   **eval_scores(r, evecs, answerable, chunk_doc)}
            setups.append(row)
            print(f"  {method:5s} build {row['build_ms']:8.1f} ms  {row['qps']:7d} q/s  "
                  f"vs exact {row['recall_vs_exact@10']:.3f}  hit@5 {row['hit@5']:.3f}  MRR {row['mrr']:.3f}")

        # the sweep: same index files, only the query-time setting changes
        def sweep_row(method, param, value, r):
            res, qps = timed_search(r, qvecs, K_EXACT, args.repeats)
            s = eval_scores(r, evecs, answerable, chunk_doc)
            sweep.append({"config": cfg, "method": method, "param": param, "value": value, "qps": round(qps),
                          "ms_per_query": round(1000 / qps, 3),
                          "recall_vs_exact@10": round(recall_vs_exact(res, exact), 3),
                          "chunk_hit@5": s["chunk_hit@5"], "mrr": s["mrr"]})
            print(f"  {method:4s} {param}={value:<4d} {sweep[-1]['qps']:7d} q/s  "
                  f"vs exact {sweep[-1]['recall_vs_exact@10']:.3f}  chunk_hit@5 {s['chunk_hit@5']:.3f}  MRR {s['mrr']:.3f}")

        sweep_row("flat", "exact", 0, exact_r)
        h = retrievers["hnsw"]
        for ef in EF_VALUES:
            h.index.hnsw.efSearch = ef
            sweep_row("hnsw", "efSearch", ef, h)
        v = retrievers["ivf"]
        for nprobe in sorted({p for p in NPROBE_VALUES if p < v.index.nlist} | {v.index.nlist}):   # nlist = search all clusters
            v.index.nprobe = nprobe
            sweep_row("ivf", "nprobe", nprobe, v)
        for r in retrievers.values():
            r.con.close()

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    for row in setups:
        row["embed_ms"] = round(emb_ms, 1)
    write_csv(RESULTS / f"compare_setups_{stamp}.csv", setups)
    write_csv(RESULTS / f"compare_sweep_{stamp}.csv", sweep)
    plot_sweep(sweep, RESULTS / f"speed_vs_accuracy_{stamp}.png")


if __name__ == "__main__":
    main()
