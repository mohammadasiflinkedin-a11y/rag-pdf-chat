import uuid
import chromadb
from sentence_transformers import SentenceTransformer
from chunking_utils import load_pdf, split_into_chunks

# (question, a keyword that the right passage should contain)
tests = [
    ("What are the main goals of AI research?", "knowledge representation"),
    ("What is machine learning?", "unsupervised"),
    ("What is an artificial neural network?", "neurons"),
    ("What is artificial general intelligence?", "AGI"),
    ("What is reinforcement learning?", "reward"),
    ("What is natural language processing?", "NLP"),
    ("What is the Turing test?", "Turing"),
]

pages = load_pdf("notes.pdf")
full_text = " ".join(t for _, t in pages).lower()
for q, kw in tests:
    if kw.lower() not in full_text:
        print(f"WARNING: '{kw}' is not in the PDF. Change the keyword for: {q}")

embedder = SentenceTransformer("all-MiniLM-L6-v2")

print("\n| chunk_size | chunks | hits (top 3) | hit rate |")
print("|---|---|---|---|")
for size in [100, 200, 400]:
    chunks = [
        c for c in split_into_chunks(pages, chunk_size=size, overlap=size // 5)
        if c["text"].strip()
    ]
    col = chromadb.Client().create_collection(f"t_{uuid.uuid4().hex}")
    col.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=embedder.encode([c["text"] for c in chunks]).tolist(),
    )
    hits = 0
    for q, kw in tests:
        res = col.query(query_embeddings=embedder.encode([q]).tolist(), n_results=3)
        if any(kw.lower() in d.lower() for d in res["documents"][0]):
            hits += 1
    print(f"| {size} | {len(chunks)} | {hits}/{len(tests)} | {hits/len(tests):.0%} |")