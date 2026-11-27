from pathlib import Path
import json
import re

INPUT_PATH  = Path("data/pages.json")
OUTPUT_PATH = Path("data/cleaned.json")


def clean_text(text):
    # Remove control characters
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", text)
    # Remove TOC dot leaders like ". . . . ."
    text = re.sub(r"(\s*\.\s*){4,}", " ", text)
    # Collapse repeated whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_document():
    if not INPUT_PATH.exists():
        raise FileNotFoundError("Run load_document.py first.")

    pages = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    cleaned_pages = [
        {"page": page["page"], "text": clean_text(page["text"])}
        for page in pages
        if page["text"].strip()          # drop blank pages
    ]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(cleaned_pages, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"Cleaned {len(cleaned_pages)} pages. Saved to {OUTPUT_PATH}.")
    return cleaned_pages


if __name__ == "__main__":
    clean_document()
