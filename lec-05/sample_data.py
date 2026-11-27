"""
sample_data.py
--------------
Simulates what a real RAG pipeline would produce:
  - A tiny "document store" (chunks from an AI textbook)
  - A list of test questions, each with:
      * retrieved_docs   – what the retriever returned
      * answer           – what the chatbot generated
      * relevant_doc_ids – the ground-truth correct docs
      * reference_answer – the gold answer (optional)
      * cost / delay     – latency/cost your RAG pipeline logged
"""

# ============================================================
# DOCUMENT STORE  (simulate chunked passages)
# ============================================================
DOCUMENT_STORE = {
    "doc_001": "Retrieval-Augmented Generation (RAG) combines a retriever and a generator. "
               "The retriever fetches relevant passages from a knowledge base, and the "
               "generator uses those passages to produce a grounded answer.",

    "doc_002": "Vector databases store embeddings of text chunks. During retrieval, the "
               "query is embedded and the top-K most similar chunks are returned using "
               "approximate nearest-neighbour (ANN) search.",

    "doc_003": "Hallucination in LLMs refers to generating content that sounds plausible "
               "but is factually incorrect or unsupported by the source documents.",

    "doc_004": "Mean Reciprocal Rank (MRR) measures the average of the reciprocal ranks "
               "of the first relevant document across a set of queries. "
               "MRR = (1/|Q|) * Σ (1 / rank_i).",

    "doc_005": "Hit Rate at K (HR@K) measures whether at least one relevant document "
               "appears in the top-K retrieved results. It is a binary metric per query.",

    "doc_006": "Groundedness measures how well the chatbot answer is supported by the "
               "retrieved context, without introducing outside or hallucinated information.",

    "doc_007": "The capital of France is Paris. The Eiffel Tower is located in Paris "
               "and was built in 1889 as the entrance arch for the 1889 World's Fair.",

    "doc_008": "Python is a high-level programming language known for its readable syntax. "
               "It is widely used in data science, machine learning, and web development.",

    "doc_009": "Cosine similarity measures the angle between two vectors. It is commonly "
               "used to compare text embeddings in information retrieval tasks.",

    "doc_010": "Precision@K is the fraction of the top-K retrieved documents that are "
               "actually relevant. It penalises systems that retrieve many irrelevant docs.",
}


def make_docs(doc_ids):
    """Return a list of {id, text} dicts for the given IDs."""
    return [{"id": did, "text": DOCUMENT_STORE[did]} for did in doc_ids]


# ============================================================
# TEST CASES
# ============================================================
TEST_CASES = [
    # ---- Q1: Good retrieval, correct answer ----
    {
        "question": "What is Retrieval-Augmented Generation (RAG)?",
        "retrieved_docs": make_docs(["doc_001", "doc_002", "doc_009"]),
        "answer": (
            "RAG is a technique that combines a retriever and a generator. "
            "The retriever fetches relevant passages from a knowledge base, "
            "and the generator uses those passages to produce a grounded answer."
        ),
        "relevant_doc_ids": ["doc_001"],
        "reference_answer": (
            "RAG combines a retriever that fetches relevant documents with a "
            "generator that uses those documents to produce accurate answers."
        ),
        "cost": 0.0004,
        "delay": 1.2,
    },

    # ---- Q2: Correct retrieval, hallucinated answer ----
    {
        "question": "How does Mean Reciprocal Rank work?",
        "retrieved_docs": make_docs(["doc_004", "doc_005", "doc_010"]),
        "answer": (
            "MRR is calculated by summing the ranks of relevant documents and "
            "dividing by the number of queries. Higher is better."
        ),
        "relevant_doc_ids": ["doc_004"],
        "reference_answer": (
            "MRR is the average of reciprocal ranks of the first relevant document "
            "across all queries: MRR = (1/|Q|) * Σ (1 / rank_i)."
        ),
        "cost": 0.0003,
        "delay": 0.9,
    },

    # ---- Q3: Missed retrieval (relevant doc not in top-K) ----
    {
        "question": "What is hallucination in language models?",
        "retrieved_docs": make_docs(["doc_001", "doc_006", "doc_009"]),  # doc_003 missing
        "answer": (
            "Hallucination is when a model generates text that sounds convincing "
            "but may not be supported by the retrieved documents."
        ),
        "relevant_doc_ids": ["doc_003"],
        "reference_answer": (
            "Hallucination refers to generating content that sounds plausible "
            "but is factually incorrect or unsupported by the source documents."
        ),
        "cost": 0.0005,
        "delay": 1.5,
    },

    # ---- Q4: Refusal (chatbot says it doesn't know) ----
    {
        "question": "What is the GDP of Mars?",
        "retrieved_docs": make_docs(["doc_007", "doc_008"]),
        "answer": "I don't know the answer to that question based on the available documents.",
        "relevant_doc_ids": [],          # no relevant doc exists
        "reference_answer": None,        # no reference answer
        "cost": 0.0002,
        "delay": 0.6,
    },

    # ---- Q5: Good retrieval, good answer, no reference ----
    {
        "question": "What is cosine similarity used for in RAG?",
        "retrieved_docs": make_docs(["doc_009", "doc_002", "doc_001"]),
        "answer": (
            "Cosine similarity is used to compare text embeddings. "
            "In RAG, the query embedding is compared to document embeddings "
            "to find the most relevant chunks."
        ),
        "relevant_doc_ids": ["doc_009", "doc_002"],
        "reference_answer": None,        # no reference — correctness will be null
        "cost": 0.0004,
        "delay": 1.1,
    },
]
