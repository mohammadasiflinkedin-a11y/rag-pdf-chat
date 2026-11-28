import os
import uuid
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
import chromadb
from chunking_utils import load_pdf, split_into_chunks

load_dotenv(override=True)
MODEL = "openai/gpt-oss-20b"

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")


@st.cache_resource
def get_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def get_client():
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        try:
            key = st.secrets["GROQ_API_KEY"]
        except Exception:
            key = None
    return Groq(api_key=key) if key else None


def build_index(file):
    pages = load_pdf(file)
    chunks = [c for c in split_into_chunks(pages) if c["text"].strip()]
    if not chunks:
        return None, 0
    embedder = get_embedder()
    collection = chromadb.Client().create_collection(f"docs_{uuid.uuid4().hex}")
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=embedder.encode([c["text"] for c in chunks]).tolist(),
        metadatas=[{"page": c["page"]} for c in chunks],
    )
    return collection, len(chunks)


def ask(collection, client, question):
    q_emb = get_embedder().encode([question]).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=3)
    docs = results["documents"][0]
    metas = results["metadatas"][0]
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
        collection, n_chunks = build_index(uploaded)
    st.session_state.file_id = file_id
    st.session_state.collection = collection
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
                answer, sources = ask(st.session_state.collection, client, question)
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