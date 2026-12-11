"""Turn an uploaded file into pages of text, then into overlapping chunks."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from html import unescape
from pathlib import Path

from documind.documents import ocr as ocr_backend

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".txt", ".md", ".markdown", ".html", ".htm", ".csv",
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

_WHITESPACE = re.compile(r"[ \t\u00a0]+")
_HEADING = re.compile(r"^\d+(\.\d+)*\.?\s+[A-Z]")
_BLANK_LINES = re.compile(r"\n{3,}")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?\u061f\u3002])\s+|\n+")


class UnsupportedDocument(ValueError):
    pass


class EmptyDocument(ValueError):
    pass


@dataclass
class Page:
    number: int | None
    text: str
    ocr: bool = False


@dataclass
class Chunk:
    document_id: str
    filename: str
    page: int | None
    ordinal: int
    text: str


def load_pages(
    filename: str,
    data: bytes,
    *,
    ocr: bool = True,
    ocr_min_chars: int = 24,
    ocr_dpi: int = 200,
    ocr_max_pages: int = 60,
) -> list[Page]:
    """Read a file's bytes into pages.

    PDFs keep their page numbers. Pages whose text layer is missing or shorter
    than `ocr_min_chars` are re-read with OCR when it is available, so a scanned
    page and a digital page can sit in the same document.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocument(
            f"{suffix or 'that file type'} is not supported. Upload one of: "
            + ", ".join(sorted(SUPPORTED_EXTENSIONS))
        )

    if suffix == ".pdf":
        pages = _pdf_pages(
            data,
            ocr=ocr,
            ocr_min_chars=ocr_min_chars,
            ocr_dpi=ocr_dpi,
            ocr_max_pages=ocr_max_pages,
        )
    elif suffix in IMAGE_EXTENSIONS:
        pages = _image_pages(data)
    elif suffix == ".docx":
        pages = _docx_pages(data)
    elif suffix in {".html", ".htm"}:
        pages = [Page(None, _html_to_text(_decode(data)))]
    else:
        pages = [Page(None, _decode(data))]

    pages = [p for p in pages if p.text and p.text.strip()]
    if not pages:
        raise EmptyDocument(
            "No extractable text in this file. If it is a scan, install OCR "
            f"(`{ocr_backend.INSTALL_HINT}`) or upload a PDF with a text layer."
        )
    return pages


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1256", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _pdf_pages(
    data: bytes,
    *,
    ocr: bool = True,
    ocr_min_chars: int = 24,
    ocr_dpi: int = 200,
    ocr_max_pages: int = 60,
) -> list[Page]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages: list[Page] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # a broken page should not sink the whole document
            text = ""
        pages.append(Page(number, text))

    if not ocr:
        return pages

    scanned = [page.number for page in pages if len(page.text.strip()) < ocr_min_chars]
    if not scanned:
        return pages

    ready, reason = ocr_backend.status()
    if not ready:
        if len(scanned) == len(pages):
            raise EmptyDocument(
                "This PDF is a scan: every page is an image, with no text layer. "
                + reason
            )
        return pages  # the pages that do have text are still worth indexing

    for number, text in ocr_backend.pdf_pages_text(
        data, scanned[:ocr_max_pages], dpi=ocr_dpi
    ).items():
        if not text.strip():
            continue
        for page in pages:
            if page.number == number:
                page.text = text
                page.ocr = True
    return pages


def _image_pages(data: bytes) -> list[Page]:
    ready, reason = ocr_backend.status()
    if not ready:
        raise EmptyDocument("This is an image, so its text has to be read with OCR. " + reason)
    text = ocr_backend.image_text(data)
    if not text.strip():
        raise EmptyDocument("OCR found no readable text in this image.")
    return [Page(None, text, ocr=True)]


def _docx_pages(data: bytes) -> list[Page]:
    import docx

    document = docx.Document(io.BytesIO(data))
    blocks = [_terminated(paragraph.text) for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))
    return [Page(None, "\n".join(blocks))]


def _terminated(paragraph: str) -> str:
    """Give a docx paragraph its full stop so a heading stays its own sentence."""
    paragraph = paragraph.strip()
    if paragraph and not paragraph.endswith((".", ":", "!", "?")):
        return paragraph + "."
    return paragraph


def _html_to_text(raw: str) -> str:
    without_scripts = re.sub(
        r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw
    )
    with_breaks = re.sub(r"(?i)<(br|/p|/div|/li|/h[1-6])[^>]*>", "\n", without_scripts)
    text = re.sub(r"<[^>]+>", " ", with_breaks)
    return unescape(text)


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE.sub(" ", text)
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        # A numbered heading on its own line ("4. Cancellation") gets a full stop so
        # the sentence splitter keeps it out of the sentence that follows it.
        if _HEADING.match(line) and len(line) < 70 and not line.endswith((".", ":", "!", "?")):
            line += "."
        lines.append(line)
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def _split(text: str, size: int, overlap: int) -> list[str]:
    """Split text into pieces of about `size` characters, overlapping by `overlap`."""
    text = _normalize(text)
    if not text:
        return []
    if len(text) <= size:
        return [text]

    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]
    pieces: list[str] = []
    current: list[str] = []
    length = 0

    for sentence in sentences:
        while len(sentence) > size:  # a single huge sentence: cut it hard
            head, sentence = sentence[:size], sentence[size:]
            if current:
                pieces.append(" ".join(current))
                current, length = [], 0
            pieces.append(head)
        if length + len(sentence) + 1 > size and current:
            pieces.append(" ".join(current))
            tail: list[str] = []
            tail_length = 0
            for previous in reversed(current):
                if tail_length + len(previous) > overlap:
                    break
                tail.insert(0, previous)
                tail_length += len(previous) + 1
            current = tail
            length = tail_length
        current.append(sentence)
        length += len(sentence) + 1

    if current:
        pieces.append(" ".join(current))
    return [p.strip() for p in pieces if p.strip()]


def chunk_pages(
    document_id: str,
    filename: str,
    pages: list[Page],
    size: int = 900,
    overlap: int = 150,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    ordinal = 0
    for page in pages:
        for piece in _split(page.text, size, overlap):
            chunks.append(
                Chunk(
                    document_id=document_id,
                    filename=filename,
                    page=page.number,
                    ordinal=ordinal,
                    text=piece,
                )
            )
            ordinal += 1
    return chunks
