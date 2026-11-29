# Chat with your PDF (RAG app)

**Live demo:** https://rag-pdf-chat-n3trmc5k3cgahc8hjfx5fw.streamlit.app/

Upload a PDF, ask questions, and get answers based only on that document, with page numbers as sources.


## Problem
Language models can make up answers. This app retrieves the relevant parts of a document first and tells the model to answer only from them, so answers can be checked.

## How it works
1. Read the PDF and split it into ~200-word chunks (40-word overlap), keeping page numbers
2. Turn each chunk into an embedding with `all-MiniLM-L6-v2`
3. Store embeddings in ChromaDB
4. For each question, find the 3 closest chunks
5. Send them with the question to an LLM (`openai/gpt-oss-20b` on Groq), told to answer only from the context

**Stack:** Python, Streamlit, sentence-transformers, ChromaDB, Groq API

## Results
Tested on a Wikipedia PDF on artificial intelligence with 10 questions (8 answerable, 2 not in the document).

- Answerable questions: 8 of 8 correct
- Off-topic questions correctly refused: 2 of 2

Full table: [evaluation_results.md](evaluation_results.md)

## Limitations
- Scanned PDFs (images) are not supported, only PDFs with real text
- Wikipedia citation marks like [1] stay in the text
- Evaluation covers one document and 10 questions, graded by hand
- Retrieval sometimes returns related but not exact chunks

## Run it yourself
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # then put your own Groq API key in .env
streamlit run app.py
```

## What I'd improve next
Retrieve more chunks for broad questions, clean citation marks like [1] out of the text, add OCR for scanned PDFs, and grade answers on a larger question set.

*Test document: Wikipedia article "Artificial intelligence".*
## Chunk-size experiment
I tested three chunk sizes on 7 questions about one document (the Wikipedia article "Artificial intelligence") and checked whether the right passage appeared in the top 3 retrieved chunks.

| Chunk size | Chunks | Hits (top 3) | Hit rate |
|---|---|---|---|
| 100 | 407 | 6/7 | 86% |
| 200 | 212 | 7/7 | 100% |
| 400 | 111 | 7/7 | 100% |

Smallest chunks missed one question. 200 and 400 both found every answer, so this test can't separate them. Limitation: only 7 questions on one document, so treat this as a sanity check, not a benchmark.
