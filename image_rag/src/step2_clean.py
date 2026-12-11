"""Step 2: Clean OCR-extracted page text while preserving page numbers."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

HEADER_FOOTER_PATTERNS = [
    re.compile(r"^\s*INTRODUCTION TO ARTIFICIAL INTELLIGENCE(?:\s+Page\s*\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*AI\s*&\s*ML\s*Infographic\s*\d+\s*of\s*\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*Page\s*\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*\d+\s*/\s*\d*\s*$"),
    re.compile(r"^\s*Created as a short learning booklet\s*$", re.IGNORECASE),
]

BULLET_PATTERN = re.compile(r"^[\u2022\u25cf\u25cb\u25aa\u2713\u2714\u2611\u2605\u26a1\u27a4/\-\*]+\s*")
WHITESPACE_PATTERN = re.compile(r"[ \t\u00a0]+")


def normalize_text(text: str) -> str:
    """Normalize Unicode characters, quotes, dashes, and hyphenated line breaks."""
    text = unicodedata.normalize("NFKC", text)
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": " - ",
        "\u2192": "->",
        "\ufb01": "fi",
        "\ufb02": "fl",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Fix common OCR confusion of "Al" (uppercase A + lowercase l) for "AI"
    text = re.sub(r"\bAl\b", "AI", text)
    return text


def clean_page_text(raw_text: str) -> tuple[str, dict[str, int]]:
    """Clean one page's OCR text and return cleaned text plus removal counts."""
    stats = {
        "headers_footers_removed": 0,
        "page_numbers_removed": 0,
        "duplicates_removed": 0,
    }
    normalized = normalize_text(raw_text)
    seen_lines: set[str] = set()
    cleaned_lines: list[str] = []

    for line in normalized.splitlines():
        line = WHITESPACE_PATTERN.sub(" ", line).strip()
        if not line:
            continue

        if any(pattern.match(line) for pattern in HEADER_FOOTER_PATTERNS):
            if re.search(r"page\s*\d+|\d+\s*/\s*\d+", line, re.IGNORECASE):
                stats["page_numbers_removed"] += 1
            else:
                stats["headers_footers_removed"] += 1
            continue

        line = re.sub(r"\s+Page\s*\d+\s*$", "", line, flags=re.IGNORECASE).strip()
        line = BULLET_PATTERN.sub("- ", line)
        line = WHITESPACE_PATTERN.sub(" ", line).strip()
        if not line or len(line) == 1 and not line.isalnum():
            continue

        dedupe_key = line.lower()
        if dedupe_key in seen_lines:
            stats["duplicates_removed"] += 1
            continue
        seen_lines.add(dedupe_key)
        cleaned_lines.append(line)

    cleaned = "\n".join(cleaned_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, stats


def clean_pages(
    pages: list[dict[str, Any]], output_path: Path | None = None
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Clean all OCR pages and aggregate cleaning statistics."""
    cleaned_pages: list[dict[str, Any]] = []
    totals = {
        "pages": len(pages),
        "raw_chars": 0,
        "cleaned_chars": 0,
        "headers_footers_removed": 0,
        "page_numbers_removed": 0,
        "duplicates_removed": 0,
    }

    for page in pages:
        raw_text = page.get("raw_text", "")
        cleaned_text, stats = clean_page_text(raw_text)
        totals["raw_chars"] += len(raw_text)
        totals["cleaned_chars"] += len(cleaned_text)
        for key in ("headers_footers_removed", "page_numbers_removed", "duplicates_removed"):
            totals[key] += stats[key]

        cleaned_pages.append(
            {
                "page_number": page["page_number"],
                "source": page.get("source", ""),
                "image_path": page.get("image_path", ""),
                "text": cleaned_text,
            }
        )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(cleaned_pages, indent=2, ensure_ascii=False))

    return cleaned_pages, totals
