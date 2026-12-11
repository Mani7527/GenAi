# Image-to-Text RAG Pipeline (`image_rag`)

A modular **Image-to-Text Retrieval-Augmented Generation (RAG)** assistant built over PDFs whose information lives inside images/infographics (applied to `data/ai_ml_pdf_with_five_infographic_images.pdf`), following the required 8-step assignment pipeline.

## Pipeline Architecture

1. **Load & Extract (`src/step1_load_extract.py`)** — Renders every PDF page to PNG (`data/page_images/`) and runs OCR (`Image -> text`) while preserving the `page_number` metadata.
2. **Clean (`src/step2_clean.py`)** — Performs whitespace cleanup, header/footer removal, page-number removal from body text, duplicate-line removal, and Unicode/OCR text normalization.
3. **Chunk (`src/step3_chunk.py`)** — Performs **Semantic Chunking** by embedding sentence units with `all-MiniLM-L6-v2` and splitting at semantic similarity drops.
4. **Embed (`src/step4_embed.py`)** — Encodes chunks with Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`).
5. **Vector Store (`src/step5_vector_store.py`)** — Stores chunks, embeddings, and page metadata in persistent **ChromaDB** (`chroma_db/`).
6. **Retrieve (`src/step6_retrieve.py`)** — **Hybrid Search RAG** combining **BM25** keyword search + **Dense** vector search merged with **Reciprocal Rank Fusion (RRF)** (`Top K = 3`).
7. **Generate Answer (`src/step7_generate.py`)** — Uses Gemini (`gemini-2.5-flash`) to answer strictly from retrieved context, cite `[Page X]`, and refuse when information is not in the document.
8. **Evaluate (`src/step8_evaluate.py`)** — Compares **A. Naive RAG baseline** (plain top-3 dense search) against **B. Required pipeline** across `golden_test_set.csv` on `Hit Rate @ 3`, `MRR`, `Answer Correctness`, `Faithfulness`, and `Refusal Rate`.

## Setup

```bash
cd image_rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your Gemini API key to `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

## Run

Run the full fresh pipeline (Steps 1–8 + 3 Demo Questions, saving `results.csv` and `terminal_output.txt`):
```bash
.venv/bin/python main.py
```

Run with an interactive instructor Q&A prompt after the demo:
```bash
.venv/bin/python main.py --interactive
```

Run Steps 1–6 and retrieval evaluation without an LLM API key:
```bash
.venv/bin/python main.py --skip-llm
```

Query an already-indexed database interactively:
```bash
.venv/bin/python ask.py
```

## Project Files

- `main.py` — Runs Steps 1–8 from a fresh start, prints one block per step, and writes `terminal_output.txt` and `results.csv`.
- `ask.py` — Interactive Q&A CLI over the existing ChromaDB index.
- `src/` — Modular implementations of Steps 1–8 (`step1_load_extract.py` through `step8_evaluate.py`) and `vision_ocr.swift`.
- `data/ai_ml_pdf_with_five_infographic_images.pdf` — Input PDF containing booklet pages and 5 embedded AI/ML infographics.
- `golden_test_set.csv` — 10 golden evaluation questions (7 answerable + 3 refusal questions).
- `results.csv` — Per-question evaluation output comparing Baseline A vs Required B.
- `terminal_output.txt` — Captured terminal output blocks for Steps 1–8 and the 3 demo questions.

## Observed Evaluation Results (`K = 3`, `gemini-3.5-flash-lite`)

| Pipeline | Hit Rate @ 3 | MRR | Answer Correctness | Faithfulness | Refusal Rate |
| --- | --- | --- | --- | --- | --- |
| `A_Naive_Dense_Baseline` | `0.7143` | `0.6429` | `0.9000` | `0.9000` | `1.0000` |
| `B_Required_Hybrid_RAG` | `1.0000` | `0.8571` | `0.9000` | `1.0000` | `1.0000` |


