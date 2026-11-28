import os
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
import chromadb
from chunking_utils import load_pdf, split_into_chunks

load_dotenv(override=True)
api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    raise SystemExit("GROQ_API_KEY not found. Check your .env file.")

client = Groq(api_key=api_key)
MODEL = "openai/gpt-oss-20b"

# Build the search index
pages = load_pdf("notes.pdf")
chunks = split_into_chunks(pages)
embedder = SentenceTransformer("all-MiniLM-L6-v2")
db = chromadb.Client().create_collection("docs")
db.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=[c["text"] for c in chunks],
    embeddings=embedder.encode([c["text"] for c in chunks]).tolist(),
    metadatas=[{"page": c["page"]} for c in chunks],
)

def ask(question):
    # 1. Find the 3 most relevant chunks
    q_emb = embedder.encode([question]).tolist()
    results = db.query(query_embeddings=q_emb, n_results=3)
    docs = results["documents"][0]
    metas = results["metadatas"][0]

    # 2. Put them in the prompt, labeled with page numbers
    context = "\n\n".join(
        f"[Page {m['page']}] {d}" for d, m in zip(docs, metas)
    )

    # 3. Ask the LLM to answer only from that context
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
    pages_used = sorted({m["page"] for m in metas})
    return answer, pages_used

if __name__ == "__main__":
    while True:
        q = input("\nAsk a question (or type quit): ")
        if q.strip().lower() in ("quit", "exit"):
            break
        answer, pages_used = ask(q)
        print("\nAnswer:", answer)
        print("Sources: pages", pages_used)