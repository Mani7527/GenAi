
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

pdf_path = "sample_company_profile.pdf"

if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"PDF file not found: {pdf_path}")

loader = PyPDFLoader(pdf_path)
documents = loader.load()

print(f"PDF loaded: {len(documents)} pages")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

print(f"Total chunks created: {len(chunks)}")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully")

vectorstore = Chroma(
    collection_name="company_data",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

ids = [f"company_chunk_{i}" for i in range(len(chunks))]

existing = vectorstore.get(ids=ids)
existing_ids = set(existing["ids"])

new_chunks = []
new_ids = []

for chunk, chunk_id in zip(chunks, ids):
    if chunk_id not in existing_ids:
        new_chunks.append(chunk)
        new_ids.append(chunk_id)

if new_chunks:
    vectorstore.add_documents(
        documents=new_chunks,
        ids=new_ids
    )

print(f"New chunks stored: {len(new_chunks)}")
print("Successfully stored documents in ChromaDB!")
print("Database location: ./chroma_db")
