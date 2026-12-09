# Lec 10 Assignment — PDF RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot for querying PDF documents using LangChain, HuggingFace embeddings (`all-MiniLM-L6-v2`), ChromaDB, Ollama (`llama3.2`), and Streamlit.

## Files

- `load.py` — Streamlit web app for uploading a PDF, creating semantic chunks, storing embeddings in ChromaDB, and chatting with the document.
- `retrieve.py` — Ingests `sample_company_profile.pdf` into a persistent ChromaDB vector store (`./chroma_db`).
- `split.py` — CLI RAG chatbot querying the ChromaDB vector store with Ollama.
- `ask.py` — Helper query function for retrieving context from ChromaDB.
- `sample_company_profile.pdf` — Sample fictional company profile PDF.
