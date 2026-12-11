"""Step 6: Hybrid Search RAG (BM25 + Dense Search merged with Reciprocal Rank Fusion)."""

from __future__ import annotations

import re
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "what", "when", "where", "which", "who", "why", "with",
}
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization with stopword filtering for BM25."""
    return [tok for tok in TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


class HybridRetriever:
    """Hybrid retriever combining ChromaDB dense search and BM25 via RRF."""

    def __init__(
        self,
        collection: chromadb.Collection,
        embed_model: SentenceTransformer,
        rrf_k: int = 60,
    ) -> None:
        self.collection = collection
        self.embed_model = embed_model
        self.rrf_k = rrf_k

        records = collection.get(include=["documents", "metadatas"])
        self.ids: list[str] = records["ids"]
        self.documents: list[str] = records["documents"]
        self.metadatas: list[dict[str, Any]] = records["metadatas"]
        self.id_to_idx: dict[str, int] = {doc_id: idx for idx, doc_id in enumerate(self.ids)}

        tokenized_corpus = [tokenize(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def retrieve(self, query: str, top_k: int = 3, candidate_pool: int = 10) -> list[dict[str, Any]]:
        """Retrieve top_k chunks using Dense + BM25 fused with Reciprocal Rank Fusion."""
        if not self.ids:
            return []

        n_candidates = min(candidate_pool, len(self.ids))
        query_emb = self.embed_model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )[0].tolist()

        dense_res = self.collection.query(
            query_embeddings=[query_emb],
            n_results=n_candidates,
            include=["distances"],
        )
        dense_ids = dense_res["ids"][0]
        dense_dists = dense_res["distances"][0]
        dense_ranks: dict[str, tuple[int, float]] = {
            cid: (rank, float(1.0 - dist))
            for rank, (cid, dist) in enumerate(zip(dense_ids, dense_dists), start=1)
        }

        query_tokens = tokenize(query)
        bm25_scores = (
            self.bm25.get_scores(query_tokens)
            if self.bm25 is not None and query_tokens
            else [0.0] * len(self.ids)
        )
        bm25_ranked_indices = sorted(
            range(len(self.ids)),
            key=lambda idx: float(bm25_scores[idx]),
            reverse=True,
        )[:n_candidates]
        bm25_ranks: dict[str, tuple[int, float]] = {
            self.ids[idx]: (rank, float(bm25_scores[idx]))
            for rank, idx in enumerate(bm25_ranked_indices, start=1)
            if float(bm25_scores[idx]) > 0.0
        }

        candidate_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        scored: list[dict[str, Any]] = []
        for cid in candidate_ids:
            idx = self.id_to_idx[cid]
            d_rank, d_sim = dense_ranks.get(cid, (None, 0.0))
            b_rank, b_score = bm25_ranks.get(cid, (None, 0.0))

            rrf_score = 0.0
            if d_rank is not None:
                rrf_score += 1.0 / (self.rrf_k + d_rank)
            if b_rank is not None:
                rrf_score += 1.0 / (self.rrf_k + b_rank)

            scored.append(
                {
                    "chunk_id": cid,
                    "page_number": int(self.metadatas[idx]["page_number"]),
                    "source": self.metadatas[idx].get("source", ""),
                    "text": self.documents[idx],
                    "rrf_score": round(rrf_score, 6),
                    "dense_rank": d_rank,
                    "dense_similarity": round(d_sim, 4),
                    "bm25_rank": b_rank,
                    "bm25_score": round(b_score, 4),
                }
            )

        scored.sort(
            key=lambda item: (item["rrf_score"], item["dense_similarity"]),
            reverse=True,
        )
        return scored[:top_k]


class BaselineDenseRetriever:
    """Naive RAG baseline retriever using plain top-k dense vector search."""

    def __init__(
        self,
        collection: chromadb.Collection,
        embed_model: SentenceTransformer,
    ) -> None:
        self.collection = collection
        self.embed_model = embed_model

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve top_k chunks purely by dense embedding similarity."""
        count = self.collection.count()
        if count == 0:
            return []

        query_emb = self.embed_model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )[0].tolist()
        res = self.collection.query(
            query_embeddings=[query_emb],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        results: list[dict[str, Any]] = []
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(
                res["ids"][0],
                res["documents"][0],
                res["metadatas"][0],
                res["distances"][0],
            ),
            start=1,
        ):
            results.append(
                {
                    "chunk_id": cid,
                    "page_number": int(meta["page_number"]),
                    "source": meta.get("source", ""),
                    "text": doc,
                    "dense_rank": rank,
                    "dense_similarity": round(float(1.0 - dist), 4),
                }
            )
        return results
