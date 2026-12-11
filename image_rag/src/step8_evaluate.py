"""Step 8: Evaluate Naive RAG baseline (A) vs Required Hybrid RAG pipeline (B) at K=3."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import pandas as pd
from google import genai

from src.config import LLM_MODEL_NAME, REFUSAL_TEXT
from src.step7_generate import call_llm_with_retry, format_context, generate_answer


REFUSAL_MARKERS = (
    "cannot answer",
    "not in the provided document",
    "does not contain information",
    "not mentioned in the",
    "not provided in the",
    "no information",
)


def is_refusal_response(answer: str) -> bool:
    """Detect whether the model answer properly refused an out-of-scope question."""
    lower = answer.lower().strip()
    return any(marker in lower for marker in REFUSAL_MARKERS)


def compute_retrieval_hit_and_rr(
    chunks: list[dict[str, Any]],
    expected_page: int,
    expected_keyword: str,
) -> tuple[int, float]:
    """Compute Hit@K (1 or 0) and Reciprocal Rank@K matching page and/or keyword."""
    kw = expected_keyword.strip().lower()
    for rank, chunk in enumerate(chunks, start=1):
        page_match = expected_page > 0 and int(chunk["page_number"]) == expected_page
        kw_match = bool(kw) and kw in chunk["text"].lower()
        if (kw and kw_match) or (not kw and page_match) or (page_match and not kw):
            return 1, 1.0 / rank
    return 0, 0.0


def judge_answer(
    client: genai.Client,
    question: str,
    reference_answer: str,
    answer: str,
    chunks: list[dict[str, Any]],
    should_refuse: bool,
    model_name: str = LLM_MODEL_NAME,
) -> tuple[int, int, int]:
    """Return (answer_correctness, faithfulness, refusal_correct)."""
    if should_refuse:
        refused = 1 if is_refusal_response(answer) else 0
        # A proper refusal is both faithful to the missing context and correct
        return refused, refused, refused

    context = format_context(chunks)
    verdict = call_llm_with_retry(
        client,
        f"Question: {question}\n"
        f"Reference Answer: {reference_answer}\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Candidate Answer: {answer}\n\n"
        "Evaluate two criteria and reply with ONLY two lines:\n"
        "CORRECTNESS: YES or NO (Does Candidate Answer convey the core facts of Reference Answer without wrong additions?)\n"
        "FAITHFULNESS: YES or NO (Is every factual claim in Candidate Answer directly supported by Retrieved Context?)",
        model_name=model_name,
    ).upper()
    correctness = 1 if "CORRECTNESS: YES" in verdict else 0
    faithfulness = 1 if "FAITHFULNESS: YES" in verdict else 0
    return correctness, faithfulness, 0


def load_golden_set(csv_path: Path) -> list[dict[str, Any]]:
    """Load golden_test_set.csv rows with parsed types."""
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    "id": int(raw["id"]),
                    "question": raw["question"].strip(),
                    "reference_answer": raw["reference_answer"].strip(),
                    "expected_page": int(raw["expected_page"] or 0),
                    "expected_keyword": raw.get("expected_keyword", "").strip(),
                    "should_refuse": raw["should_refuse"].strip().lower() == "true",
                }
            )
    return rows


def evaluate_pipeline(
    pipeline_name: str,
    retriever: Any,
    golden_rows: list[dict[str, Any]],
    client: genai.Client | None,
    top_k: int = 3,
    model_name: str = LLM_MODEL_NAME,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate one pipeline across all golden test questions."""
    detailed_rows: list[dict[str, Any]] = []

    for row in golden_rows:
        t0 = time.perf_counter()
        chunks = retriever.retrieve(row["question"], top_k=top_k)
        retrieved_pages = [int(c["page_number"]) for c in chunks]

        if row["should_refuse"]:
            hit, rr = None, None
        else:
            hit, rr = compute_retrieval_hit_and_rr(
                chunks, row["expected_page"], row["expected_keyword"]
            )

        if client is not None:
            answer = generate_answer(
                row["question"], chunks, client=client, model_name=model_name
            )
            correctness, faithfulness, refusal_ok = judge_answer(
                client=client,
                question=row["question"],
                reference_answer=row["reference_answer"],
                answer=answer,
                chunks=chunks,
                should_refuse=row["should_refuse"],
                model_name=model_name,
            )
        else:
            answer = "[SKIPPED: GEMINI_API_KEY not configured]"
            correctness, faithfulness, refusal_ok = None, None, None

        latency = round(time.perf_counter() - t0, 3)
        detailed_rows.append(
            {
                "pipeline": pipeline_name,
                "question_id": row["id"],
                "question": row["question"],
                "should_refuse": row["should_refuse"],
                "expected_page": row["expected_page"],
                "retrieved_pages": str(retrieved_pages),
                "hit_at_3": hit,
                "rr_at_3": round(rr, 4) if rr is not None else None,
                "answer_correctness": correctness,
                "faithfulness": faithfulness,
                "refusal_correct": refusal_ok if row["should_refuse"] else None,
                "latency_sec": latency,
                "answer": answer,
            }
        )

    answerable = [r for r in detailed_rows if not r["should_refuse"]]
    refusable = [r for r in detailed_rows if r["should_refuse"]]

    summary: dict[str, Any] = {
        "pipeline": pipeline_name,
        "hit_rate_at_3": round(
            sum(r["hit_at_3"] for r in answerable) / max(1, len(answerable)), 4
        ),
        "mrr": round(sum(r["rr_at_3"] for r in answerable) / max(1, len(answerable)), 4),
    }
    if client is not None:
        summary["answer_correctness"] = round(
            sum(r["answer_correctness"] for r in detailed_rows) / len(detailed_rows), 4
        )
        summary["faithfulness"] = round(
            sum(r["faithfulness"] for r in detailed_rows) / len(detailed_rows), 4
        )
        summary["refusal_rate"] = round(
            sum(r["refusal_correct"] for r in refusable) / max(1, len(refusable)), 4
        )
    else:
        summary["answer_correctness"] = None
        summary["faithfulness"] = None
        summary["refusal_rate"] = None

    return detailed_rows, summary


def save_results_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write per-question evaluation results to results.csv."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
