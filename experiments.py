"""
Retrieval experiment harness.

Runs several retrieval configurations over the same question set and prints one
comparison table. Each config is a separate measurement so you can say exactly
what a single change bought you.

Configs (change ONE thing at a time - that is the point):
  vector_200_k3           baseline: embedding search, 200-word chunks, top 3
  vector_200_k5           same, but return 5 chunks instead of 3
  hybrid_200_k3           BM25 keyword + embedding, fused by reciprocal rank
  rerank_200_k3           embedding search -> cross-encoder reranker, top 3
  hybrid_rerank_200_k3    keyword + embedding -> reranker, top 3
  vector_100_k3           100-word chunks
  vector_400_k3           400-word chunks

Metrics:
  Hit@k     share of questions where a correct page appears in the top k
  MRR@k     mean reciprocal rank of the first correct page (0 if not in top k)
  Recall@F  share of questions where a correct page is anywhere in the F
            candidates we fetched (upper bound before reranking/truncation)

Usage (from the rag-project folder, venv active):
    python experiments.py
"""

import csv
import math
import os
import sys
from collections import Counter

import chromadb
from sentence_transformers import SentenceTransformer

from chunking_utils import load_pdf, split_into_chunks
from rerank import rerank

PAGES_DIR = "eval_docs"
QUESTIONS = "eval_questions.csv"
OUT_FILE = "experiment_results.csv"

# (name, method, chunk_size, overlap, fetch_k, final_k)
CONFIGS = [
    ("vector_200_k3",        "vector", 200, 40, 20, 3),
    ("vector_200_k5",        "vector", 200, 40, 20, 5),
    ("hybrid_200_k3",        "hybrid", 200, 40, 20, 3),
    ("rerank_200_k3",        "rerank", 200, 40, 20, 3),
    ("hybrid_rerank_200_k3", "hybrid_rerank", 200, 40, 20, 3),
    ("vector_100_k3",        "vector", 100, 20, 20, 3),
    ("vector_400_k3",        "vector", 400, 80, 20, 3),
]


def ok_pages_of(row):
    """All pages that count as a correct answer for this question."""
    ok = set()
    if row["page"].strip().isdigit():
        ok.add(int(row["page"]))
    also = (row.get("also_ok_pages") or "").replace(",", ";")
    for part in also.split(";"):
        if part.strip().isdigit():
            ok.add(int(part))
    return ok


def tokenize(text):
    return [t for t in "".join(
        ch.lower() if ch.isalnum() else " " for ch in text
    ).split() if t]


class BM25:
    """Small BM25 scorer so keyword search needs no extra dependency."""

    def __init__(self, token_lists, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.n = len(token_lists)
        self.doc_len = [len(t) for t in token_lists]
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.tf = [Counter(t) for t in token_lists]
        df = Counter()
        for toks in token_lists:
            for t in set(toks):
                df[t] += 1
        self.idf = {
            t: math.log(1 + (self.n - df[t] + 0.5) / (df[t] + 0.5))
            for t in df
        }

    def scores(self, query_tokens):
        out = []
        for i in range(self.n):
            s = 0.0
            dl = self.doc_len[i]
            for t in query_tokens:
                f = self.tf[i].get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                    s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            out.append(s)
        return out


def reciprocal_rank_fusion(*rankings, k=60):
    """Fuse several best-first lists of indices into one ordering."""
    scores = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


def build_doc_index(doc, chunk_size, overlap, embedder):
    """Load a PDF, chunk it, embed it, and return chroma collection + chunks."""
    pages = load_pdf(os.path.join(PAGES_DIR, doc))
    chunks = [c for c in split_into_chunks(pages, chunk_size, overlap) if c["text"].strip()]
    collection = chromadb.Client().create_collection(
        f"{doc}_{chunk_size}_{overlap}_{abs(hash(doc)) % 100000}"
    )
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=embedder.encode([c["text"] for c in chunks]).tolist(),
        metadatas=[{"page": c["page"]} for c in chunks],
    )
    return collection, chunks, len(pages)


def rank_chunks(method, question, collection, chunks, bm25, embedder, fetch_k):
    """Return a best-first list of chunk indices for one question."""
    n = len(chunks)
    k = min(fetch_k, n)

    q_emb = embedder.encode([question]).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=k)
    ids = [int(i) for i in res["ids"][0]]
    vector_order = ids

    if method == "vector":
        return vector_order

    if method in ("hybrid", "hybrid_rerank"):
        bm_scores = bm25.scores(tokenize(question))
        bm_order = sorted(range(n), key=lambda i: bm_scores[i], reverse=True)[:k]
        fused = reciprocal_rank_fusion(vector_order, bm_order)
    else:
        fused = vector_order

    if method in ("rerank", "hybrid_rerank"):
        candidates = [{"text": chunks[i]["text"], "page": chunks[i]["page"], "idx": i}
                      for i in fused]
        reranked = rerank(question, candidates)
        return [c["idx"] for c in reranked]

    return fused


def main():
    with open(QUESTIONS, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    answerable = [r for r in rows if r["page"].strip().isdigit()]
    print(f"answerable questions: {len(answerable)}  "
          f"refusals (not scored here): {len(rows) - len(answerable)}")
    if not answerable:
        sys.exit("No answerable rows found.")

    docs = sorted({r["doc"] for r in answerable})
    missing = [d for d in docs if not os.path.exists(os.path.join(PAGES_DIR, d))]
    if missing:
        sys.exit(f"Missing PDFs, run download_docs.py first: {missing}")

    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # Cache indexes by (doc, chunk_size, overlap) so configs with the same
    # chunking do not rebuild and re-embed.
    cache = {}
    needed = {(cs, ov) for (_, _, cs, ov, _, _) in CONFIGS}
    for doc in docs:
        for (cs, ov) in sorted(needed):
            collection, chunks, n_pages = build_doc_index(doc, cs, ov, embedder)
            bm25 = BM25([tokenize(c["text"]) for c in chunks])
            cache[(doc, cs, ov)] = (collection, chunks, bm25)
            print(f"  indexed {doc} @ {cs}/{ov}: {n_pages} pages -> {len(chunks)} chunks")

    all_results = []
    print()
    print(f"{'config':<24} {'n':>3} {'Hit@k':>7} {'MRR@k':>7} {'Recall@F':>9}")
    print("-" * 56)

    for (name, method, cs, ov, fetch_k, final_k) in CONFIGS:
        items = []
        for r in answerable:
            collection, chunks, bm25 = cache[(r["doc"], cs, ov)]
            order = rank_chunks(method, r["question"], collection, chunks, bm25,
                                embedder, fetch_k)
            pages = [chunks[i]["page"] for i in order]
            ok = ok_pages_of(r)
            rank = next((i + 1 for i, p in enumerate(pages) if p in ok), None)
            items.append({
                "config": name, "doc": r["doc"], "type": r["type"],
                "question": r["question"], "ok_pages": sorted(ok),
                "topk_pages": pages[:final_k], "rank": rank if rank else "",
            })

        n = len(items)
        hit = sum(1 for x in items if x["rank"] and x["rank"] <= final_k)
        mrr = sum(1.0 / x["rank"] for x in items if x["rank"] and x["rank"] <= final_k)
        rec = sum(1 for x in items if x["rank"])
        print(f"{name:<24} {n:>3} {hit / n:>6.0%} {mrr / n:>7.3f} {rec / n:>8.0%}")
        all_results.extend(items)

    with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
        w.writeheader()
        w.writerows(all_results)
    print(f"\nPer-question results saved to {OUT_FILE}")

    # Per-document breakdown for the baseline and the best-looking hybrid,
    # so you can see where each change helped or hurt.
    print("\nPer-document Hit@k (baseline vs hybrid vs rerank):")
    print(f"{'doc':<40} {'baseline':>9} {'hybrid':>8} {'rerank':>8}")
    for doc in docs:
        line = f"{doc:<40}"
        for name in ("vector_200_k3", "hybrid_200_k3", "rerank_200_k3"):
            xs = [x for x in all_results if x["config"] == name and x["doc"] == doc]
            k = 3
            h = sum(1 for x in xs if x["rank"] and x["rank"] <= k)
            line += f" {h / len(xs):>8.0%}"
        print(line)


if __name__ == "__main__":
    main()
