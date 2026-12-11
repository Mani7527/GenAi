"""Configuration constants for the Image-to-Text RAG pipeline."""

from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

PDF_PATH = Path(
    os.getenv(
        "PDF_PATH",
        str(BASE_DIR / "data" / "ai_ml_pdf_with_five_infographic_images.pdf"),
    )
)
PAGE_IMAGES_DIR = BASE_DIR / "data" / "page_images"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_OCR_JSON = PROCESSED_DIR / "ocr_pages.json"
CLEANED_JSON = PROCESSED_DIR / "cleaned_pages.json"
CHUNKS_JSON = PROCESSED_DIR / "semantic_chunks.json"

CHROMA_DIR = BASE_DIR / "chroma_db"
CHROMA_COLLECTION = "image_rag_required"
BASELINE_CHROMA_DIR = BASE_DIR / "chroma_db_baseline"
BASELINE_COLLECTION = "image_rag_baseline"

GOLDEN_TEST_CSV = BASE_DIR / "golden_test_set.csv"
RESULTS_CSV = BASE_DIR / "results.csv"
TERMINAL_OUTPUT_TXT = BASE_DIR / "terminal_output.txt"

EMBED_MODEL_NAME = os.getenv(
    "EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
LLM_MODEL_NAME = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
OCR_ENGINE = os.getenv("OCR_ENGINE", "auto")

TOP_K = 3
RRF_K = 60
RENDER_DPI = 220

REFUSAL_TEXT = (
    "I cannot answer this because the provided document does not contain "
    "information about this question."
)
