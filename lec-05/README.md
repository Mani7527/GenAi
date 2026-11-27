# GSoC & LFX 2027 Guide — PDF RAG Chatbot

A multi-file RAG project built on the same architecture as the teacher's reference.
It answers questions about the **Open Source to GSoC & LFX 2027 Guide** by Vikas Patel.

Uses:
- **PyPDF** for PDF text extraction
- **Fixed-character chunking** with overlap
- **Sentence Transformers** (`all-MiniLM-L6-v2`) for embeddings
- **ChromaDB** for persistent vector storage
- **Cross-Encoder** (`ms-marco-MiniLM-L-6-v2`) for reranking
- **Gemini** (`gemini-2.5-flash`) for grounded answers
- **Hit Rate@K** for retrieval evaluation

---

## 1. Setup

```bash
python3 -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

## 2. Add your API key

```bash
cp .env.example .env              # or just edit .env directly
```

Add your Gemini API key inside `.env`:
```
GEMINI_API_KEY=your_key_here
```
Get a free key → https://aistudio.google.com/apikey

## 3. Run the pipeline (in order)

```bash
python load_document.py     # PDF → data/pages.json
python clean_document.py    # pages.json → data/cleaned.json
python chunk_document.py    # cleaned.json → data/chunks.json
python vector_database.py   # chunks → ChromaDB (chroma_db/)
python chatbot.py           # start the chatbot!
```

Re-run all steps if you replace the PDF.

## 4. Evaluate retrieval

```bash
python evaluation.py
```

Edit `test_dataset` in `evaluation.py` to add your own questions.

## 5. Project structure

```
lec-05/
├── documents/
│   └── sample.pdf                  ← the GSoC & LFX 2027 guide
├── data/                           ← generated (gitignored)
│   ├── pages.json
│   ├── cleaned.json
│   └── chunks.json
├── chroma_db/                      ← generated (gitignored)
├── load_document.py
├── clean_document.py
├── chunk_document.py
├── embeddings.py
├── vector_database.py
├── cross_encoder.py
├── chatbot.py                      ← main chatbot (run this)
├── evaluation.py
├── evaluator.py                    ← teacher's LLM-judge evaluator
├── sample_data.py                  ← sample RAG test cases
├── main.py                         ← runs the LLM-judge evaluation
├── requirements.txt
├── .env                            ← your API key (gitignored)
└── README.md
```

## Notes

- First run downloads `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` models (~100 MB, one-time).
- Gemini calls require internet and a valid API key.
- Tune `MIN_RERANK_SCORE` in `chatbot.py` after testing with your own questions.
