"""
main.py
-------
Entry point for the RAG Evaluation project.

Usage:
    python main.py

What it does:
1. Loads 5 simulated RAG test cases from sample_data.py
2. Runs each through the evaluator (retrieval metrics + Gemini LLM judge)
3. Prints per-question results and an overall summary
4. Saves results to evaluation_results.json
"""

import json
import time

from evaluator import evaluate_question, display_results
from sample_data import TEST_CASES


def run_evaluation():
    results = []

    print("Starting RAG Evaluation...")
    print(f"Total test cases: {len(TEST_CASES)}\n")

    for i, test in enumerate(TEST_CASES, start=1):
        print(f"Evaluating question {i}/{len(TEST_CASES)}: {test['question'][:60]}...")

        result = evaluate_question(
            question=test["question"],
            retrieved_docs=test["retrieved_docs"],
            answer=test["answer"],
            relevant_doc_ids=test["relevant_doc_ids"],
            reference_answer=test.get("reference_answer"),
            k=5,
            cost=test.get("cost", 0.0),
            delay=test.get("delay", 0.0),
        )

        results.append(result)

        # Small pause to avoid rate-limiting Gemini API
        if i < len(TEST_CASES):
            time.sleep(1)

    # Display all results + summary table in terminal
    display_results(results)

    # Save to JSON for further analysis
    output_path = "evaluation_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    run_evaluation()
