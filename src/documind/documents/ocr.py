"""OCR for pages that have no text layer.

A PDF from a scanner is a picture of text: pypdf returns an empty string for
every page. This module renders such a page with PyMuPDF and recognises the
characters with RapidOCR, whose ONNX models ship inside the package.

Both live in ``requirements-ocr.txt`` so the core service installs in a second
and without a 30 MB model. When they are missing, ``status()`` says why and the
loader raises a readable error instead of indexing a blank page.
"""

from __future__ import annotations

import re
import threading

INSTALL_HINT = "pip install -r requirements-ocr.txt"

_engine = None
_engine_lock = threading.Lock()
_missing_reason: str | None = None

# PP-OCR drops spaces in Latin text: "NorthwindEmployeeHandbook", "1.Annual".
# These two rules put the most damaging ones back, and leave everything else
# alone: they never split inside a word of one case, so "iPhone" survives.
_SPACE_BEFORE_CAPITAL = re.compile(r"(?<=[a-z])(?=[A-Z][a-z])")
_SPACE_AFTER_PUNCTUATION = re.compile(r"(?<=[.!?:;])(?=[A-Za-z])")
_SPACE_AFTER_DIGIT = re.compile(r"(?<=\d)(?=[A-Za-z]{2,})")


def status() -> tuple[bool, str]:
    """Whether OCR can run here, and if not, the reason to show the user."""
    global _missing_reason
    if _engine is not None:
        return True, ""
    if _missing_reason is not None:
        return False, _missing_reason
    for module in ("pymupdf", "rapidocr_onnxruntime"):
        try:
            __import__(module)
        except ImportError:
            _missing_reason = (
                "OCR is not installed on this server: "
                f"`{INSTALL_HINT}` adds it (PyMuPDF + RapidOCR)."
            )
            return False, _missing_reason
    return True, ""


def _load_engine():
    """One recogniser per process; loading it takes about a second."""
    global _engine
    with _engine_lock:
        if _engine is None:
            from rapidocr_onnxruntime import RapidOCR

            _engine = RapidOCR()
        return _engine


def image_text(image_bytes: bytes) -> str:
    """Recognise the text in one image (PNG, JPEG, TIFF, BMP, WebP)."""
    engine = _load_engine()
    result, _ = engine(image_bytes)
    if not result:
        return ""
    lines = [line[1] for line in result if line and len(line) > 1 and line[1]]
    return tidy("\n".join(lines))


def pdf_pages_text(
    pdf_bytes: bytes, page_numbers: list[int], dpi: int = 200
) -> dict[int, str]:
    """OCR the given 1-based page numbers of a PDF. Returns {page_number: text}."""
    if not page_numbers:
        return {}
    import pymupdf

    texts: dict[int, str] = {}
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        for number in page_numbers:
            if not 1 <= number <= document.page_count:
                continue
            page = document[number - 1]
            pixmap = page.get_pixmap(dpi=dpi)
            texts[number] = image_text(pixmap.tobytes("png"))
    return texts


def tidy(raw: str) -> str:
    """Clean up the recogniser's line output before it is chunked."""
    lines: list[str] = []
    for line in raw.splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        line = _SPACE_BEFORE_CAPITAL.sub(" ", line)
        line = _SPACE_AFTER_PUNCTUATION.sub(" ", line)
        line = _SPACE_AFTER_DIGIT.sub(" ", line)
        lines.append(line)
    return "\n".join(lines).strip()
