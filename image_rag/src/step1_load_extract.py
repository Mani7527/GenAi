"""Step 1: Render PDF pages to images and extract text via OCR while keeping page numbers."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image
import pytesseract


SWIFT_SOURCE = Path(__file__).resolve().parent / "vision_ocr.swift"
VISION_BINARY = Path(__file__).resolve().parent.parent / "artifacts" / "vision_ocr"


def render_pdf_pages(
    pdf_path: Path, output_dir: Path, dpi: int = 220
) -> list[tuple[int, Path]]:
    """Render every page of a PDF to PNG images and return (page_number, path)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_png in output_dir.glob("page_*.png"):
        old_png.unlink()

    doc = pymupdf.open(str(pdf_path))
    rendered: list[tuple[int, Path]] = []
    for page_idx, page in enumerate(doc, start=1):
        img_path = output_dir / f"page_{page_idx:02d}.png"
        pix = page.get_pixmap(dpi=dpi)
        pix.save(str(img_path))
        rendered.append((page_idx, img_path))
    doc.close()
    return rendered


def _ocr_with_apple_vision(image_paths: list[Path]) -> dict[str, str]:
    """Run macOS Apple Vision OCR over a batch of page images."""
    if not VISION_BINARY.exists() or (
        SWIFT_SOURCE.stat().st_mtime > VISION_BINARY.stat().st_mtime
    ):
        VISION_BINARY.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["swiftc", "-O", str(SWIFT_SOURCE), "-o", str(VISION_BINARY)],
            check=True,
        )

    proc = subprocess.run(
        [str(VISION_BINARY), *[str(p) for p in image_paths]],
        check=True,
        capture_output=True,
        text=True,
    )
    items = json.loads(proc.stdout)
    return {item["image_path"]: item["text"] for item in items}


def _ocr_with_tesseract(image_paths: list[Path]) -> dict[str, str]:
    """Run Tesseract OCR over a batch of page images."""
    out: dict[str, str] = {}
    for img_path in image_paths:
        with Image.open(img_path) as img:
            out[str(img_path)] = pytesseract.image_to_string(img)
    return out


def select_ocr_engine(preferred: str = "auto") -> str:
    """Select the available OCR backend."""
    has_swiftc = shutil.which("swiftc") is not None and SWIFT_SOURCE.exists()
    has_tesseract = shutil.which("tesseract") is not None

    if preferred == "tesseract":
        if not has_tesseract:
            raise RuntimeError("OCR_ENGINE=tesseract requested, but `tesseract` binary not found.")
        return "tesseract"
    if preferred == "vision":
        if not has_swiftc:
            raise RuntimeError("OCR_ENGINE=vision requested, but macOS `swiftc` not found.")
        return "vision"
    if has_swiftc:
        return "apple_vision"
    if has_tesseract:
        return "tesseract"
    raise RuntimeError("No OCR backend found (neither macOS `swiftc` nor `tesseract`).")


def load_and_extract(
    pdf_path: Path,
    images_dir: Path,
    output_path: Path | None = None,
    dpi: int = 220,
    preferred_engine: str = "auto",
) -> list[dict[str, Any]]:
    """Convert PDF pages to images, OCR every page, and keep page numbers."""
    rendered = render_pdf_pages(pdf_path=pdf_path, output_dir=images_dir, dpi=dpi)
    image_paths = [path for _, path in rendered]
    engine = select_ocr_engine(preferred_engine)

    if engine == "apple_vision":
        texts_by_path = _ocr_with_apple_vision(image_paths)
    else:
        texts_by_path = _ocr_with_tesseract(image_paths)

    pages: list[dict[str, Any]] = []
    for page_num, img_path in rendered:
        raw_text = texts_by_path.get(str(img_path), "")
        pages.append(
            {
                "page_number": page_num,
                "source": pdf_path.name,
                "image_path": str(img_path),
                "ocr_engine": engine,
                "raw_text": raw_text,
            }
        )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(pages, indent=2, ensure_ascii=False))

    return pages
