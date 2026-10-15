# 📚 RAG Q&A System with Google Gemini & ChromaDB

An interactive Retrieval-Augmented Generation (RAG) system built with LangChain, Chroma vector database, and Google Gemini. It ingests PDF documents, chunks and embeds the content, and provides accurate document-grounded answers in an interactive CLI prompt.

---

## 📁 Project Structure

```text
lec-02/
├── .env.example                               # Template for API keys
├── .gitignore                                 # Ignores .env, db/, and bytecode
├── Complete_Trees_DSA_Learning_Guide.pdf      # Sample DSA guide for ingestion
├── requirements.txt                           # Dependencies list
├── ingest.py                                  # PDF ingestion & vector embedding script
├── ask.py                                     # Interactive Q&A CLI application
└── README.md                                  # Instructions & documentation
```

---

## 🚀 Getting Started

### 1. Set Up Environment Variables
Copy `.env.example` to `.env` and add your Google Gemini API Key:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Ingest the Document
Run `ingest.py` to chunk the PDF and generate vector embeddings stored in `./db`:
```bash
python ingest.py
```
*(Optionally pass a custom PDF: `python ingest.py path/to/document.pdf`)*

### 4. Ask Questions
Start the interactive Q&A session:
```bash
python ask.py
```
Type your questions to query the ingested knowledge base, and type `exit` or `quit` to exit.
