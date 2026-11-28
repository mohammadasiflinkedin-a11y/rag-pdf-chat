from pypdf import PdfReader

def load_pdf(path):
    reader = PdfReader(path)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append((page_number, text))
    return pages

def split_into_chunks(pages, chunk_size=200, overlap=40):
    chunks = []
    for page_number, text in pages:
        words = text.split()
        start = 0
        while start < len(words):
            end = start + chunk_size
            chunks.append({
                "text": " ".join(words[start:end]),
                "page": page_number,
            })
            if end >= len(words):
                break
            start += chunk_size - overlap
    return chunks

pages = load_pdf("notes.pdf")
chunks = split_into_chunks(pages)
print("Number of chunks:", len(chunks))
print(chunks[0])