"""Step 3: Semantic Chunking using SBERT sentence embeddings."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_into_sentences(text: str) -> list[str]:
    """Reflow wrapped OCR lines into sentences/clauses while preserving natural prose."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        # Join single OCR line breaks cleanly with spaces so multi-line labels stay intact
        reflowed = " ".join(line.strip() for line in para.splitlines() if line.strip())
        for sent in SENTENCE_SPLIT_RE.split(reflowed):
            sent = sent.strip()
            if sent:
                units.append(sent)
    return units


def semantic_chunk_page(
    page_text: str,
    page_number: int,
    source: str,
    model: SentenceTransformer,
    breakpoint_percentile: float = 25.0,
    min_chunk_chars: int = 320,
    max_chunk_chars: int = 800,
) -> list[dict[str, Any]]:
    """Group sentences on a page into semantically coherent chunks."""
    sentences = split_into_sentences(page_text)
    if not sentences:
        return []
    if len(sentences) == 1 or len(" ".join(sentences)) <= min_chunk_chars:
        full_text = " ".join(sentences).strip()
        return [
            {
                "chunk_id": f"p{page_number:02d}_c01",
                "page_number": page_number,
                "source": source,
                "text": full_text,
                "sentence_count": len(sentences),
                "char_len": len(full_text),
            }
        ]

    embeddings = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
    similarities = [
        float(np.dot(embeddings[i], embeddings[i + 1]))
        for i in range(len(embeddings) - 1)
    ]
    threshold = float(np.percentile(similarities, breakpoint_percentile))

    groups: list[list[str]] = [[sentences[0]]]
    for idx, sent in enumerate(sentences[1:]):
        current_text = " ".join(groups[-1])
        sim = similarities[idx]
        should_split = (
            (sim < threshold and len(current_text) >= min_chunk_chars)
            or (
                len(current_text) + 1 + len(sent) > max_chunk_chars
                and len(current_text) >= min_chunk_chars
            )
        )
        if should_split:
            groups.append([sent])
        else:
            groups[-1].append(sent)

    # Merge any tiny trailing chunk back into its predecessor so no orphan fragments exist
    if len(groups) > 1 and len(" ".join(groups[-1])) < 100:
        groups[-2].extend(groups[-1])
        groups.pop()

    chunks: list[dict[str, Any]] = []
    for c_idx, group in enumerate(groups, 1):
        chunk_text = " ".join(group).strip()
        chunks.append(
            {
                "chunk_id": f"p{page_number:02d}_c{c_idx:02d}",
                "page_number": page_number,
                "source": source,
                "text": chunk_text,
                "sentence_count": len(group),
                "char_len": len(chunk_text),
            }
        )
    return chunks


def semantic_chunk_pages(
    cleaned_pages: list[dict[str, Any]],
    model: SentenceTransformer,
    output_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run semantic chunking across all cleaned pages."""
    all_chunks: list[dict[str, Any]] = []
    for page in cleaned_pages:
        page_chunks = semantic_chunk_page(
            page_text=page["text"],
            page_number=page["page_number"],
            source=page.get("source", ""),
            model=model,
        )
        all_chunks.extend(page_chunks)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False))

    return all_chunks


def fixed_chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[dict[str, Any]]:
    """Create fixed-character baseline chunks for Naive RAG comparison (Step 8A)."""
    chunks: list[dict[str, Any]] = []
    for page in pages:
        text = " ".join((page.get("text") or page.get("raw_text") or "").split())
        if not text:
            continue
        start = 0
        c_idx = 1
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(
                    {
                        "chunk_id": f"base_p{page['page_number']:02d}_c{c_idx:02d}",
                        "page_number": page["page_number"],
                        "source": page.get("source", ""),
                        "text": piece,
                        "char_len": len(piece),
                    }
                )
                c_idx += 1
            start += max(1, chunk_size - overlap)
    return chunks
