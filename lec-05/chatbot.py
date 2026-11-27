"""
chatbot.py
----------
RAG chatbot over the GSoC & LFX 2027 guide.

Usage:
    python chatbot.py

Requires vector_store.json (run ingest.py first).
Type 'exit' or 'quit' to stop.
"""

import os
import json
import math
from google import genai
from dotenv import load_dotenv

load_dotenv()

STORE_PATH  = "vector_store.json"
EMBED_MODEL = "text-embedding-004"
CHAT_MODEL  = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TOP_K       = 5          # how many chunks to retrieve per query

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# ─── 1. Load vector store ────────────────────────────────────────────────────

def load_store(path: str) -> list[dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"'{path}' not found. Run  python ingest.py  first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ─── 2. Cosine similarity ────────────────────────────────────────────────────

def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot   = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


# ─── 3. Retrieve top-K chunks ────────────────────────────────────────────────

def retrieve(query: str, store: list[dict], k: int = TOP_K) -> list[dict]:
    response  = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query
    )
    q_emb = response.embeddings[0].values

    scored = [
        {**chunk, "score": cosine_similarity(q_emb, chunk["embedding"])}
        for chunk in store
    ]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


# ─── 4. Build prompt and generate answer ────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant for Indian CS students who want to 
get into Google Summer of Code (GSoC) or LFX Mentorship 2027.

Answer ONLY based on the retrieved context below. If the answer is not in the 
context, say "I don't have that information in the guide."

Be concise, friendly, and practical. Use bullet points where helpful.
"""

def ask(question: str, store: list[dict], history: list[dict]) -> tuple[str, list[dict]]:
    # Retrieve relevant chunks
    top_chunks = retrieve(question, store)
    context    = "\n\n---\n\n".join(
        f"[Page {c['page']}]\n{c['text']}" for c in top_chunks
    )

    # Build conversation history as a single string
    history_text = ""
    for turn in history[-6:]:           # last 3 turns (6 messages)
        history_text += f"User: {turn['user']}\nAssistant: {turn['assistant']}\n\n"

    full_prompt = f"""{SYSTEM_PROMPT}

CONVERSATION HISTORY:
{history_text}

RETRIEVED CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:"""

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=full_prompt
    )
    answer = response.text.strip()

    # Update history
    history.append({"user": question, "assistant": answer})

    return answer, history


# ─── 5. CLI chat loop ────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  GSoC & LFX 2027 Guide Chatbot")
    print("  Powered by Gemini + RAG")
    print("  Type 'exit' or 'quit' to stop")
    print("=" * 60 + "\n")

    store   = load_store(STORE_PATH)
    history = []

    print(f"Loaded {len(store)} chunks from the guide. Ready!\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "bye"):
            print("Goodbye! Good luck with GSoC / LFX!")
            break

        answer, history = ask(question, store, history)
        print(f"\nBot: {answer}\n")


if __name__ == "__main__":
    main()
