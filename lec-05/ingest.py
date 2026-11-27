"""
ingest.py
---------
Reads the PDF, splits it into overlapping chunks,
generates Gemini embeddings, and saves the vector
store to vector_store.json.

Run ONCE before chatbot.py:
    python ingest.py
"""

import os
import json
import re
import pypdf
from google import genai
from dotenv import load_dotenv

load_dotenv()

PDF_PATH   = "Open_Source_GSoC_LFX_2027_Guide.pdf"
STORE_PATH = "vector_store.json"
EMBED_MODEL = "text-embedding-004"

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# ─── 1. Extract text from PDF ────────────────────────────────────────────────

def extract_pages(pdf_path: str) -> list[dict]:
    reader = pypdf.PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # clean up excessive whitespace / dots from TOC
        text = re.sub(r"(\s*\.\s*){4,}", " ", text)
        text = re.sub(r"\s{3,}", " ", text).strip()
        if len(text) > 50:          # skip nearly-empty pages
            pages.append({"page": i, "text": text})
    return pages


# ─── 2. Chunk pages with overlap ─────────────────────────────────────────────

def chunk_pages(pages: list[dict], chunk_size=800, overlap=150) -> list[dict]:
    chunks = []
    chunk_id = 0
    for page in pages:
        text = page["text"]
        words = text.split()
        start = 0
        while start < len(words):
            end = start + chunk_size
            chunk_text = " ".join(words[start:end])
            chunks.append({
                "id": f"chunk_{chunk_id:04d}",
                "page": page["page"],
                "text": chunk_text
            })
            chunk_id += 1
            if end >= len(words):
                break
            start = end - overlap
    return chunks


# ─── 3. Embed all chunks ─────────────────────────────────────────────────────

def embed_chunks(chunks: list[dict]) -> list[dict]:
    print(f"Embedding {len(chunks)} chunks …")
    result = []
    for i, chunk in enumerate(chunks, start=1):
        response = client.models.embed_content(
            model=EMBED_MODEL,
            contents=chunk["text"]
        )
        embedding = response.embeddings[0].values
        result.append({**chunk, "embedding": embedding})
        if i % 10 == 0:
            print(f"  {i}/{len(chunks)} done")
    return result


# ─── 4. Save to disk ─────────────────────────────────────────────────────────

def save_store(store: list[dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(store, f)
    print(f"Vector store saved → {path}  ({len(store)} chunks)")


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Reading {PDF_PATH} …")
    pages  = extract_pages(PDF_PATH)
    print(f"Extracted {len(pages)} non-empty pages")

    chunks = chunk_pages(pages)
    print(f"Created {len(chunks)} chunks")

    store  = embed_chunks(chunks)
    save_store(store, STORE_PATH)
    print("\nDone! Now run:  python chatbot.py")
