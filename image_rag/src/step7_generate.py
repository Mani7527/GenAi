"""Step 7: Grounded answer generation with page citations and refusal handling."""

from __future__ import annotations

import os
import re
import time
from typing import Any

from google import genai
from google.genai.errors import APIError

from src.config import LLM_MODEL_NAME, REFUSAL_TEXT

_LAST_CALL_TS = 0.0
MIN_CALL_INTERVAL_SEC = 4.2


def get_gemini_client() -> genai.Client:
    """Create an authenticated Google GenAI client from GEMINI_API_KEY."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add your key to image_rag/.env before running LLM generation."
        )
    return genai.Client(api_key=api_key)


def _extract_retry_delay(exc: APIError, default_delay: float = 62.0) -> float:
    """Parse Gemini RetryInfo seconds if provided, else use a safe 1-minute cooldown."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
    if match:
        return float(match.group(1)) + 2.0
    return default_delay


def call_llm_with_retry(
    client: genai.Client,
    prompt: str,
    model_name: str = LLM_MODEL_NAME,
    max_retries: int = 5,
) -> str:
    """Invoke Gemini with free-tier RPM pacing and RetryInfo-aware backoff."""
    global _LAST_CALL_TS
    for attempt in range(max_retries):
        elapsed = time.monotonic() - _LAST_CALL_TS
        if elapsed < MIN_CALL_INTERVAL_SEC:
            time.sleep(MIN_CALL_INTERVAL_SEC - elapsed)
        try:
            _LAST_CALL_TS = time.monotonic()
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            return (response.text or "").strip()
        except APIError as exc:
            is_retryable = getattr(exc, "code", None) in {429, 500, 503, 504}
            if not is_retryable or attempt == max_retries - 1:
                raise
            delay = (
                _extract_retry_delay(exc)
                if getattr(exc, "code", None) == 429
                else 2 ** (attempt + 1)
            )
            time.sleep(delay)
    return ""


def format_context(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with explicit page labels for citation."""
    blocks = []
    for idx, chunk in enumerate(chunks, 1):
        blocks.append(
            f"[Chunk {idx} | Page {chunk['page_number']}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def generate_answer(
    question: str,
    chunks: list[dict[str, Any]],
    client: genai.Client,
    model_name: str = LLM_MODEL_NAME,
) -> str:
    """Generate a strictly grounded answer citing pages, or refuse if absent."""
    if not chunks:
        return REFUSAL_TEXT

    context_text = format_context(chunks)
    prompt = f"""You are a precise document QA assistant.
Follow these strict rules:
1. Answer ONLY using facts explicitly stated in the Retrieved Context below. Do NOT use outside knowledge.
2. Cite the exact page number(s) inline in brackets, e.g. [Page 8], matching the [Page X] labels in the context.
3. If the Retrieved Context does not contain enough information to answer the question, respond ONLY with this exact sentence:
{REFUSAL_TEXT}
4. Keep the answer concise, accurate, and directly tied to the retrieved context.

Retrieved Context:
{context_text}

Question: {question}
Answer:"""
    return call_llm_with_retry(client, prompt, model_name=model_name) or REFUSAL_TEXT
