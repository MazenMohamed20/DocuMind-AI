"""Turn an uploaded document into plain text.

Supports plain text (`.txt`, `.md`), PDF (`.pdf`) and Word (`.docx`).
Anything else is rejected with `UnsupportedDocument`.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import PurePath

import docx
import pypdf

SUPPORTED_SUFFIXES = frozenset({".txt", ".md", ".pdf", ".docx"})
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class UnsupportedDocument(ValueError):
    """The file type is not one this module can read."""


class DocumentReadError(ValueError):
    """The file type is supported but the bytes could not be read."""


@dataclass(frozen=True)
class ExtractedDocument:
    """Text pulled out of one uploaded file."""

    filename: str
    suffix: str
    text: str

    @property
    def characters(self) -> int:
        return len(self.text)

    @property
    def words(self) -> int:
        return len(self.text.split())


def suffix_of(filename: str) -> str:
    """Lower-cased suffix of a filename, empty when there is none."""
    return PurePath(filename or "").suffix.lower()


def _read_plain(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _read_pdf(data: bytes) -> str:
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages]
    except Exception as exc:  # pypdf raises a wide range of errors
        raise DocumentReadError("could not read the PDF") from exc
    return "\n".join(pages).strip()


def _read_docx(data: bytes) -> str:
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise DocumentReadError("could not read the Word document") from exc

    blocks = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            blocks.append("\t".join(cell.text for cell in row.cells))
    return "\n".join(block for block in blocks if block).strip()


def extract_text(filename: str, data: bytes) -> ExtractedDocument:
    """Extract the text of one document.

    Raises `UnsupportedDocument` for an unknown suffix and `DocumentReadError`
    when a supported file cannot be parsed.
    """
    suffix = suffix_of(filename)

    if suffix not in SUPPORTED_SUFFIXES:
        allowed = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise UnsupportedDocument(
            f"unsupported document type {suffix or '(none)'}; expected one of {allowed}"
        )

    if not data:
        raise DocumentReadError("the file is empty")

    if suffix in {".txt", ".md"}:
        text = _read_plain(data)
    elif suffix == ".pdf":
        text = _read_pdf(data)
    else:
        text = _read_docx(data)

    return ExtractedDocument(filename=filename, suffix=suffix, text=text)
