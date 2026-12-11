"""Interactive Q&A script using the indexed ChromaDB vector store and Hybrid RRF retrieval."""

from __future__ import annotations

from src.config import CHROMA_COLLECTION, CHROMA_DIR, EMBED_MODEL_NAME, LLM_MODEL_NAME, RRF_K, TOP_K
from src.step4_embed import load_embedding_model
from src.step5_vector_store import open_vector_store
from src.step6_retrieve import HybridRetriever
from src.step7_generate import generate_answer, get_gemini_client


def main() -> None:
    embed_model = load_embedding_model(EMBED_MODEL_NAME)
    collection = open_vector_store(CHROMA_DIR, CHROMA_COLLECTION)
    retriever = HybridRetriever(collection, embed_model, rrf_k=RRF_K)
    client = get_gemini_client()

    print("Image-to-Text RAG Assistant ready! Ask a question (or type 'exit'):")
    while True:
        question = input("\nQuestion: ").strip()
        if not question or question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        chunks = retriever.retrieve(question, top_k=TOP_K)
        answer = generate_answer(question, chunks, client=client, model_name=LLM_MODEL_NAME)
        pages = [c["page_number"] for c in chunks]
        print(f"Retrieved Pages (Top {TOP_K} RRF): {pages}")
        print(f"Answer: {answer}")


if __name__ == "__main__":
    main()
