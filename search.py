from chunking_utils import load_pdf, split_into_chunks
from sentence_transformers import SentenceTransformer
import chromadb

# 1. Read and split the PDF
pages = load_pdf("notes.pdf")
chunks = split_into_chunks(pages)
print("Chunks:", len(chunks))

# 2. Turn every chunk into numbers (embeddings)
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode([c["text"] for c in chunks]).tolist()

# 3. Store them in a vector database
db = chromadb.Client().create_collection("docs")
db.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=[c["text"] for c in chunks],
    embeddings=embeddings,
    metadatas=[{"page": c["page"]} for c in chunks],
)

# 4. Ask a question and find the best chunks
question = "What are the main goals of AI research?"
q_embedding = model.encode([question]).tolist()
results = db.query(query_embeddings=q_embedding, n_results=3)

for text, meta in zip(results["documents"][0], results["metadatas"][0]):
    print("\n--- Page", meta["page"], "---")
    print(text[:300])