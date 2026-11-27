from cross_encoder import rerank_documents

# ─── Test dataset ──────────────────────────────────────────────────────────
# Each entry needs:
#   question      – what a student would ask
#   relevant_text – a distinctive phrase that MUST appear in a correct chunk
#
# These phrases are taken directly from the GSoC & LFX 2027 guide.

test_dataset = [
    {
        "question": "What is the GSoC stipend for India?",
        "relevant_text": "purchasing power"
    },
    {
        "question": "What is the LFX eligibility rule that students miss?",
        "relevant_text": "recurring contributor"
    },
    {
        "question": "When do GSoC 2027 contributor applications open?",
        "relevant_text": "mid to end March"
    },
    {
        "question": "What is Hit Rate at K?",
        "relevant_text": "hit rate"
    },
    {
        "question": "What should a Level 1 beginner do in December 2026?",
        "relevant_text": "merged PRs"
    },
    {
        "question": "What is a cross-encoder used for in RAG?",
        "relevant_text": "rerank"
    },
    {
        "question": "What are good first issue labels to look for?",
        "relevant_text": "good first issue"
    },
    {
        "question": "What is the LFX stipend for India?",
        "relevant_text": "1,300"
    },
]


def hit_rate_at_k(dataset, k=5):
    if not dataset:
        print("Test dataset is empty.")
        return 0.0

    hits = 0
    for item in dataset:
        question      = item["question"]
        relevant_text = item["relevant_text"].casefold()

        results = rerank_documents(question, top_k=k, fetch_k=10)

        found = any(
            relevant_text in result["text"].casefold()
            for result in results
        )
        hits += int(found)

        print(f"Question : {question}")
        print(f"Hit      : {found}\n")

    score = hits / len(dataset)
    print("========== HIT RATE EVALUATION ==========")
    print(f"Total questions : {len(dataset)}")
    print(f"Successful hits : {hits}")
    print(f"Hit Rate@{k}    : {score:.2f} ({score * 100:.1f}%)")
    return score


if __name__ == "__main__":
    hit_rate_at_k(test_dataset, k=5)
