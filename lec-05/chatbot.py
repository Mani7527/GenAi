import os
import time
from dotenv import load_dotenv
from google import genai

from cross_encoder import rerank_documents

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing. Add your key to the .env file."
    )

GEMINI_MODEL    = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

# Cross-Encoder scores are not probabilities.
# Tune this after testing with your own questions.
MIN_RERANK_SCORE = -10.0

client = genai.Client(api_key=API_KEY)


def ask_question(question):
    documents = rerank_documents(question, top_k=5, fetch_k=10)

    if not documents:
        return "I don't know. The answer is not in the document."

    best_score = documents[0]["rerank_score"]
    if best_score < MIN_RERANK_SCORE:
        return "I don't know. The answer is not in the document."

    context = "\n\n".join(
        f"[Page {doc['page']}] {doc['text']}" for doc in documents
    )

    prompt = f"""
You are a helpful study assistant for Indian CS students preparing for
Google Summer of Code (GSoC) or LFX Mentorship 2027.

Answer the question using ONLY the context provided below.
If the context does not contain the answer, reply exactly:
I don't know. The answer is not in the document.
Do not use outside knowledge or invent facts.
Keep the answer clear, concise and practical.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    # Retry up to 4 times on 503/429 (server busy / rate limit)
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )
            answer = getattr(response, "text", None)
            return answer.strip() if answer else "No text response was returned."
        except Exception as e:
            err = str(e)
            if ("503" in err or "429" in err) and attempt < 3:
                wait = 2 ** attempt          # 1s, 2s, 4s
                print(f"  [Server busy, retrying in {wait}s…]")
                time.sleep(wait)
            else:
                raise


if __name__ == "__main__":
    print("\n===== GSoC & LFX 2027 Guide — RAG Chatbot =====")
    print("Type 'exit' to stop.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Chatbot closed.")
            break
        if not question:
            continue

        try:
            print("\nBot:", ask_question(question))
        except Exception as error:
            print(f"An error occurred: {error}")
        print("\n" + "-" * 55)
