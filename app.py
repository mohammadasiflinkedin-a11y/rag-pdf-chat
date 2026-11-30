import os
import math
import uuid
from collections import Counter

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb
from chunking_utils import load_pdf, split_into_chunks
from rerank import rerank

load_dotenv(override=True)
MODEL = "openai/gpt-oss-20b"

# Retrieval config (winning setup from experiments.py):
#   hybrid keyword + embedding, fused by reciprocal rank,
#   then cross-encoder reranked down to FINAL_K.
CHUNK_SIZE = 200
OVERLAP = 40
FETCH_K = 20          # candidates fetched per retriever before fusion/rerank
FINAL_K = 3           # chunks passed to the LLM
# Cross-encoder score below this => treat as "not found" and refuse.
# Tune against the 14 refusal questions in eval_questions.csv.
RERANK_NOT_FOUND_THRESHOLD = 4.0

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")


@st.cache_resource
def get_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def get_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


@st.cache_resource
def get_client():
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        try:
            key = st.secrets["GROQ_API_KEY"]
        except Exception:
            key = None
    return Groq(api_key=key) if key else None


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
        self.avgdl = sum(self.doc_len) / self.n if self.n else 0.0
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


def build_index(file):
    pages = load_pdf(file)
    chunks = [c for c in split_into_chunks(pages, CHUNK_SIZE, OVERLAP)
              if c["text"].strip()]
    if not chunks:
        return None, 0, [], None
    embedder = get_embedder()
    collection = chromadb.Client().create_collection(f"docs_{uuid.uuid4().hex}")
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=embedder.encode([c["text"] for c in chunks]).tolist(),
        metadatas=[{"page": c["page"]} for c in chunks],
    )
    bm25 = BM25([tokenize(c["text"]) for c in chunks])
    return collection, len(chunks), chunks, bm25


def ask(collection, chunks, bm25, client, question):
    """Hybrid keyword + embedding search, cross-encoder rerank, then LLM.

    Returns (answer, sources). If the top reranked candidate scores below the
    refusal threshold, returns a refusal message with no sources.
    """
    embedder = get_embedder()
    n = len(chunks)

    q_emb = embedder.encode([question]).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=min(FETCH_K, n))
    vector_order = [int(i) for i in res["ids"][0]]

    q_toks = tokenize(question)
    bm_scores = bm25.scores(q_toks)
    bm_order = sorted(range(n), key=lambda i: bm_scores[i], reverse=True)[:FETCH_K]

    fused = reciprocal_rank_fusion(vector_order, bm_order)

    reranker = get_reranker()
    candidates = [
        {"text": chunks[i]["text"], "page": chunks[i]["page"], "idx": i}
        for i in fused
    ]
    reranked = rerank(question, candidates)
    top = reranked[:FINAL_K]

    # Refusal: top candidate is not relevant enough.
    if not top or top[0]["rerank_score"] < RERANK_NOT_FOUND_THRESHOLD:
        return "I couldn't find that in the document.", []

    docs = [c["text"] for c in top]
    metas = [{"page": c["page"]} for c in top]
    context = "\n\n".join(f"[Page {m['page']}] {d}" for d, m in zip(docs, metas))

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question using ONLY the context provided. "
                    "If the answer is not in the context, say: "
                    "\"I couldn't find that in the document.\" "
                    "Keep the answer short and clear."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    answer = response.choices[0].message.content
    # No sources when the model says the answer isn't in the document
    if "find that in the document" in answer.lower():
        return answer, []
    sources = [{"page": m["page"], "text": d[:300]} for d, m in zip(docs, metas)]
    return answer, sources


client = get_client()
if client is None:
    st.error("GROQ_API_KEY not found. Check your .env file or Streamlit secrets.")
    st.stop()

uploaded = st.file_uploader("Upload a PDF", type="pdf")
if uploaded is None:
    st.info("Upload a PDF to start. Use a public, non-personal document.")
    st.stop()

file_id = f"{uploaded.name}-{uploaded.size}"
if st.session_state.get("file_id") != file_id:
    with st.spinner("Reading and indexing your PDF..."):
        collection, n_chunks, chunks, bm25 = build_index(uploaded)
    st.session_state.file_id = file_id
    st.session_state.collection = collection
    st.session_state.chunks = chunks
    st.session_state.bm25 = bm25
    st.session_state.n_chunks = n_chunks
    st.session_state.messages = []

if st.session_state.collection is None:
    st.error("No text found in this PDF. Scanned PDFs need OCR, which this app doesn't do.")
    st.stop()

st.caption(f"Indexed {st.session_state.n_chunks} chunks from {uploaded.name}")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            pages = sorted({s["page"] for s in m["sources"]})
            st.caption(f"Sources: pages {pages}")

question = st.chat_input("Ask a question about the document")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                answer, sources = ask(
                    st.session_state.collection,
                    st.session_state.chunks,
                    st.session_state.bm25,
                    client,
                    question,
                )
            st.markdown(answer)
            if sources:
                pages = sorted({s["page"] for s in sources})
                st.caption(f"Sources: pages {pages}")
                with st.expander("Show source text"):
                    for s in sources:
                        st.markdown(f"**Page {s['page']}**: {s['text']}...")
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as e:
            st.error(f"Something went wrong: {e}")
