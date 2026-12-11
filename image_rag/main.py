"""End-to-end runner for the RAG Assignment · Image-to-Text Pipeline (Steps 0-8)."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
import sys
import time

from src.config import (
    BASELINE_CHROMA_DIR,
    BASELINE_COLLECTION,
    CHROMA_COLLECTION,
    CHROMA_DIR,
    CHUNKS_JSON,
    CLEANED_JSON,
    EMBED_MODEL_NAME,
    GOLDEN_TEST_CSV,
    LLM_MODEL_NAME,
    OCR_ENGINE,
    PAGE_IMAGES_DIR,
    PDF_PATH,
    RAW_OCR_JSON,
    RENDER_DPI,
    RESULTS_CSV,
    RRF_K,
    TERMINAL_OUTPUT_TXT,
    TOP_K,
)
from src.step1_load_extract import load_and_extract
from src.step2_clean import clean_pages
from src.step3_chunk import fixed_chunk_pages, semantic_chunk_pages
from src.step4_embed import embed_chunks, load_embedding_model
from src.step5_vector_store import build_vector_store
from src.step6_retrieve import BaselineDenseRetriever, HybridRetriever
from src.step7_generate import generate_answer, get_gemini_client
from src.step8_evaluate import evaluate_pipeline, load_golden_set, save_results_csv

DEMO_QUESTIONS = [
    "What are the three types of Machine Learning shown in the infographic and how does each learn?",
    "What three layers make up the Neural Network Structure in Deep Learning?",
    "What is the monthly subscription price of ChatGPT Plus according to the document?",
]


class TeeStream:
    """Mirror stdout both to the console and to an in-memory buffer for terminal_output.txt."""

    def __init__(self, primary, buffer: StringIO) -> None:
        self.primary = primary
        self.buffer = buffer

    def write(self, data: str) -> int:
        self.primary.write(data)
        self.buffer.write(data)
        return len(data)

    def flush(self) -> None:
        self.primary.flush()
        self.buffer.flush()


def print_block(title: str) -> None:
    """Print a consistent header banner for one pipeline step."""
    bar = "=" * 72
    print(f"\n{bar}\n{title}\n{bar}")


def run_pipeline(run_llm: bool = True, interactive: bool = False) -> None:
    """Run all assignment steps (0-8) from a fresh start and capture terminal_output.txt."""
    run_start = time.perf_counter()
    log_buffer = StringIO()
    tee = TeeStream(sys.stdout, log_buffer)

    with redirect_stdout(tee):
        # STEP 0: Run Info
        print_block("STEP 0: RUN INFO")
        print(f"Timestamp:        {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Input PDF:        {PDF_PATH.name}")
        print(f"OCR Engine:       {OCR_ENGINE} (DPI={RENDER_DPI})")
        print(f"Embedding Model:  {EMBED_MODEL_NAME}")
        print(f"Vector Store:     ChromaDB ({CHROMA_DIR.name})")
        print(f"Retriever:        Hybrid Search (BM25 + Dense + RRF k={RRF_K}, Top K={TOP_K})")
        print(f"LLM Model:        {LLM_MODEL_NAME}")
        print(f"Golden Test Set:  {GOLDEN_TEST_CSV.name}")

        # STEP 1: Load & Extract (OCR)
        print_block("STEP 1: LOAD & EXTRACT (Image -> Text via OCR, keeping page numbers)")
        ocr_pages = load_and_extract(
            pdf_path=PDF_PATH,
            images_dir=PAGE_IMAGES_DIR,
            output_path=RAW_OCR_JSON,
            dpi=RENDER_DPI,
            preferred_engine=OCR_ENGINE,
        )
        total_raw_chars = sum(len(p["raw_text"]) for p in ocr_pages)
        print(f"PDF: {PDF_PATH.name}")
        print(f"Pages rendered & OCR'd: {len(ocr_pages)} (engine: {ocr_pages[0]['ocr_engine']})")
        print(f"Total raw OCR characters: {total_raw_chars}")
        for sample_page in (2, 8, 10, 12):
            p = ocr_pages[sample_page - 1]
            preview = " ".join(p["raw_text"].split())[:130]
            print(f"  Page {p['page_number']:02d} ({len(p['raw_text'])} chars): {preview}...")

        # STEP 2: Clean
        print_block("STEP 2: CLEAN (Whitespace, Headers/Footers, Page Numbers, Duplicates, Normalization)")
        cleaned_pages, clean_stats = clean_pages(ocr_pages, output_path=CLEANED_JSON)
        print(f"Raw characters: {clean_stats['raw_chars']} -> Cleaned characters: {clean_stats['cleaned_chars']}")
        print(f"Headers/footers removed: {clean_stats['headers_footers_removed']}")
        print(f"Page numbers removed:    {clean_stats['page_numbers_removed']}")
        print(f"Duplicate lines removed: {clean_stats['duplicates_removed']}")
        print(f"Sample cleaned Page 10:\n{cleaned_pages[9]['text'][:260]}...")

        # STEP 3: Chunk (Semantic Chunking)
        print_block("STEP 3: CHUNK (Semantic Chunking via SBERT cosine similarity)")
        embed_model = load_embedding_model(EMBED_MODEL_NAME)
        semantic_chunks = semantic_chunk_pages(
            cleaned_pages=cleaned_pages,
            model=embed_model,
            output_path=CHUNKS_JSON,
        )
        avg_len = round(sum(c["char_len"] for c in semantic_chunks) / max(1, len(semantic_chunks)), 1)
        print(f"Semantic chunks created: {len(semantic_chunks)} (avg length: {avg_len} chars)")
        for chunk in semantic_chunks[:3]:
            print(f"  {chunk['chunk_id']} [Page {chunk['page_number']}, {chunk['char_len']} chars]: {chunk['text'][:110]}...")

        # STEP 4: Embed (Sentence Transformers all-MiniLM-L6-v2)
        print_block("STEP 4: EMBED (Sentence Transformers: all-MiniLM-L6-v2)")
        semantic_embeddings, embed_stats = embed_chunks(semantic_chunks, embed_model)
        print(f"Embedding model: {EMBED_MODEL_NAME}")
        print(f"Vectors generated: {embed_stats['num_chunks']} | Dimension: {embed_stats['embedding_dim']} | Mean L2 norm: {embed_stats['mean_norm']:.4f}")

        # STEP 5: Vector Store (ChromaDB)
        print_block("STEP 5: VECTOR STORE (ChromaDB Persistent Store)")
        req_collection, req_store_stats = build_vector_store(
            chunks=semantic_chunks,
            embeddings=semantic_embeddings,
            chroma_dir=CHROMA_DIR,
            collection_name=CHROMA_COLLECTION,
            reset=True,
        )
        print(f"Required collection '{req_store_stats['collection_name']}' stored {req_store_stats['count']} chunks at {req_store_stats['chroma_dir']}")

        baseline_chunks = fixed_chunk_pages(cleaned_pages, chunk_size=500, overlap=50)
        baseline_embeddings, _ = embed_chunks(baseline_chunks, embed_model)
        base_collection, base_store_stats = build_vector_store(
            chunks=baseline_chunks,
            embeddings=baseline_embeddings,
            chroma_dir=BASELINE_CHROMA_DIR,
            collection_name=BASELINE_COLLECTION,
            reset=True,
        )
        print(f"Baseline collection '{base_store_stats['collection_name']}' stored {base_store_stats['count']} fixed chunks for Step 8A comparison")

        # STEP 6: Retrieve (Hybrid Search RAG: BM25 + Dense + RRF, Top K = 3)
        print_block("STEP 6: RETRIEVE (Hybrid Search RAG: BM25 + Dense + RRF, Top K = 3)")
        hybrid_retriever = HybridRetriever(req_collection, embed_model, rrf_k=RRF_K)
        baseline_retriever = BaselineDenseRetriever(base_collection, embed_model)

        demo_retrievals = []
        for idx, query in enumerate(DEMO_QUESTIONS, 1):
            hits = hybrid_retriever.retrieve(query, top_k=TOP_K)
            demo_retrievals.append((query, hits))
            print(f"\n[Query {idx}] {query}")
            for rank, hit in enumerate(hits, 1):
                print(
                    f"  Rank {rank} | {hit['chunk_id']} | Page {hit['page_number']} | "
                    f"RRF={hit['rrf_score']:.5f} (dense_rank={hit['dense_rank']}, bm25_rank={hit['bm25_rank']})"
                )
                print(f"    Snippet: {hit['text'][:125]}...")

        # STEP 7: Generate Answer (LLM with citations & refusal)
        print_block("STEP 7: GENERATE ANSWER (LLM Grounded QA with Citations & Refusal)")
        client = None
        if run_llm:
            try:
                client = get_gemini_client()
                print(f"LLM Model: {LLM_MODEL_NAME}")
                for idx, (query, hits) in enumerate(demo_retrievals, 1):
                    ans = generate_answer(query, hits, client=client, model_name=LLM_MODEL_NAME)
                    pages = [h["page_number"] for h in hits]
                    print(f"\n[Demo Q{idx}] {query}")
                    print(f"  Retrieved Pages: {pages}")
                    print(f"  Answer: {ans}")
            except RuntimeError as exc:
                print(f"[INFO] {exc}")
                print("Continuing with retrieval-only evaluation (Hit Rate @ 3 and MRR).")
        else:
            print("[INFO] LLM step skipped (--skip-llm). Retrieval evaluation will still run.")

        # STEP 8: Evaluation (Baseline A vs Required B, K = 3)
        print_block("STEP 8: EVALUATION (Naive Baseline A vs Required Hybrid RAG B, K = 3)")
        golden_rows = load_golden_set(GOLDEN_TEST_CSV)
        base_rows, base_summary = evaluate_pipeline(
            "A_Naive_Dense_Baseline", baseline_retriever, golden_rows, client=client, top_k=TOP_K
        )
        req_rows, req_summary = evaluate_pipeline(
            "B_Required_Hybrid_RAG", hybrid_retriever, golden_rows, client=client, top_k=TOP_K
        )
        all_eval_rows = base_rows + req_rows
        save_results_csv(all_eval_rows, RESULTS_CSV)

        print(f"Golden test questions: {len(golden_rows)} (7 answerable, 3 refusal)\n")
        print(f"{'Pipeline':<24} | {'Hit@3':>7} | {'MRR':>7} | {'Correct':>7} | {'Faithful':>8} | {'Refusal':>7}")
        print("-" * 74)
        for s in (base_summary, req_summary):
            corr = f"{s['answer_correctness']:.4f}" if s["answer_correctness"] is not None else "N/A"
            faith = f"{s['faithfulness']:.4f}" if s["faithfulness"] is not None else "N/A"
            ref = f"{s['refusal_rate']:.4f}" if s["refusal_rate"] is not None else "N/A"
            print(
                f"{s['pipeline']:<24} | {s['hit_rate_at_3']:>7.4f} | {s['mrr']:>7.4f} | "
                f"{corr:>7} | {faith:>8} | {ref:>7}"
            )
        print(f"\nSaved per-question results to: {RESULTS_CSV}")
        total_elapsed = round(time.perf_counter() - run_start, 2)
        print(f"\nRUN COMPLETE (total time: {total_elapsed}s)")

    TERMINAL_OUTPUT_TXT.write_text(log_buffer.getvalue(), encoding="utf-8")
    print(f"\nSaved full step-by-step terminal log to: {TERMINAL_OUTPUT_TXT}")

    if interactive:
        if client is None:
            try:
                client = get_gemini_client()
            except RuntimeError as exc:
                print(f"\nCannot start interactive Q&A: {exc}")
                return
        print("\nInteractive Instructor / User Q&A (type 'exit' to quit):")
        while True:
            user_q = input("\nQuestion: ").strip()
            if not user_q or user_q.lower() in {"exit", "quit"}:
                break
            hits = hybrid_retriever.retrieve(user_q, top_k=TOP_K)
            ans = generate_answer(user_q, hits, client=client, model_name=LLM_MODEL_NAME)
            print(f"Retrieved Pages: {[h['page_number'] for h in hits]}")
            print(f"Answer: {ans}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Image-to-Text RAG Pipeline (Steps 0-8)")
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Run Steps 0-6 and retrieval evaluation without calling Gemini LLM.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive Q&A after running the fresh pipeline.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(run_llm=not args.skip_llm, interactive=args.interactive)
