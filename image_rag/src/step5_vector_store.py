"""Step 5: Persist embeddings and metadata in ChromaDB."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
import numpy as np


def build_vector_store(
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    chroma_dir: Path,
    collection_name: str,
    reset: bool = True,
) -> tuple[chromadb.Collection, dict[str, Any]]:
    """Create or load a persistent ChromaDB collection with cosine similarity."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    if reset:
        existing = {col.name for col in client.list_collections()}
        if collection_name in existing:
            client.delete_collection(name=collection_name)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    if chunks:
        collection.add(
            ids=[chunk["chunk_id"] for chunk in chunks],
            documents=[chunk["text"] for chunk in chunks],
            embeddings=embeddings.tolist(),
            metadatas=[
                {
                    "page_number": int(chunk["page_number"]),
                    "source": str(chunk.get("source", "")),
                    "char_len": int(chunk.get("char_len", len(chunk["text"]))),
                }
                for chunk in chunks
            ],
        )

    stats = {
        "collection_name": collection_name,
        "chroma_dir": str(chroma_dir),
        "count": collection.count(),
    }
    return collection, stats


def open_vector_store(
    chroma_dir: Path, collection_name: str
) -> chromadb.Collection:
    """Open an existing persistent ChromaDB collection."""
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_collection(name=collection_name)
