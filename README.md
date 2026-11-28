# Chat with your PDF (RAG app)

Upload a PDF, ask questions, and get answers based only on that document, with page numbers as sources.

![Demo](demo.png)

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

- Answerable questions: FILL IN of 8 correct
- Off-topic questions correctly refused: FILL IN of 2

Full table: [evaluation_results.md](evaluation_results.md)

## Limitations
- Scanned PDFs (images) are not supported, only PDFs with real text
- Page numbers are shown even when the app says it can't find the answer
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
FILL IN one or two ideas (for example: compare chunk sizes, hide sources on refusals, support several PDFs).

*Test document: Wikipedia article "Artificial intelligence".*