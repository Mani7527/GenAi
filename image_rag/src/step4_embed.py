"""Step 4: Embed semantic chunks using Sentence Transformers (all-MiniLM-L6-v2)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


def load_embedding_model(model_name: str) -> SentenceTransformer:
    """Load the SentenceTransformer embedding model."""
    return SentenceTransformer(model_name)


def embed_chunks(
    chunks: list[dict[str, Any]],
    model: SentenceTransformer,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Encode chunk texts into L2-normalized dense embeddings."""
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    stats = {
        "num_chunks": len(texts),
        "embedding_dim": int(embeddings.shape[1]) if len(texts) > 0 else 0,
        "mean_norm": float(np.linalg.norm(embeddings, axis=1).mean()) if len(texts) > 0 else 0.0,
    }
    return embeddings, stats
