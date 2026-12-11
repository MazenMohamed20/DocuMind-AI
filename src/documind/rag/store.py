"""SQLite-backed store for documents and chunks, with a hybrid retrieval index.

Two signals are combined at query time:

* BM25 over the chunk text, which is exact and strong on rare terms;
* cosine similarity between hashed TF-IDF vectors, which is smoother and
  survives paraphrasing and word-form differences.

The blend is a plain weighted sum, and the query also reports its *coverage*:
how much of the question's weight actually appears anywhere in the corpus. A
question the documents never discuss scores low coverage and is refused instead
of answered from the nearest neighbour.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from documind.documents.loader import Chunk
from documind.rag.embeddings import tokenize

BM25_K1 = 1.5
BM25_B = 0.75
BM25_WEIGHT = 0.6
VECTOR_WEIGHT = 0.4


@dataclass
class DocumentRecord:
    id: str
    filename: str
    content_type: str
    size_bytes: int
    page_count: int
    chunk_count: int
    uploaded_at: str

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "content_type": self.content_type,
            "size_bytes": self.size_bytes,
            "page_count": self.page_count,
            "chunk_count": self.chunk_count,
            "uploaded_at": self.uploaded_at,
        }


@dataclass
class StoredChunk:
    id: str
    document_id: str
    filename: str
    page: int | None
    ordinal: int
    text: str


@dataclass
class Hit:
    chunk: StoredChunk
    score: float
    bm25: float
    cosine: float


class DocumentStore:
    def __init__(self, db_path: Path, embedder) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._create_schema()
        self._chunks: list[StoredChunk] = []
        self._matrix = np.zeros((0, embedder.dim), dtype=np.float32)
        self._term_counts: list[Counter] = []
        self._lengths: np.ndarray = np.zeros(0, dtype=np.float32)
        self._document_frequency: Counter = Counter()
        self._avg_length = 0.0
        self._load()

    # ---------------------------------------------------------------- schema
    def _create_schema(self) -> None:
        with self._connection:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    page INTEGER,
                    ordinal INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    vector BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
                CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                """
            )

    def _load(self) -> None:
        rows = self._connection.execute(
            "SELECT id, document_id, filename, page, ordinal, text, vector FROM chunks "
            "ORDER BY document_id, ordinal"
        ).fetchall()
        self._chunks = [
            StoredChunk(
                id=row["id"],
                document_id=row["document_id"],
                filename=row["filename"],
                page=row["page"],
                ordinal=row["ordinal"],
                text=row["text"],
            )
            for row in rows
        ]
        if rows:
            self._matrix = np.vstack(
                [np.frombuffer(row["vector"], dtype=np.float32) for row in rows]
            )
        else:
            self._matrix = np.zeros((0, self.embedder.dim), dtype=np.float32)

        meta = self._connection.execute(
            "SELECT value FROM meta WHERE key = 'embedder'"
        ).fetchone()
        if meta:
            try:
                self.embedder.load_state(json.loads(meta["value"]))
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        self._build_lexical_index()

    # ------------------------------------------------------------- mutations
    def add_document(
        self,
        filename: str,
        content_type: str,
        size_bytes: int,
        page_count: int,
        chunks: list[Chunk],
    ) -> DocumentRecord:
        if not chunks:
            raise ValueError("nothing to index: the document produced no chunks")

        record = DocumentRecord(
            id=chunks[0].document_id,
            filename=filename,
            content_type=content_type or "application/octet-stream",
            size_bytes=size_bytes,
            page_count=page_count,
            chunk_count=len(chunks),
            uploaded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        with self._lock:
            with self._connection:
                self._connection.execute(
                    "INSERT INTO documents (id, filename, content_type, size_bytes, "
                    "page_count, chunk_count, uploaded_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        record.id,
                        record.filename,
                        record.content_type,
                        record.size_bytes,
                        record.page_count,
                        record.chunk_count,
                        record.uploaded_at,
                    ),
                )
                for chunk in chunks:
                    self._connection.execute(
                        "INSERT INTO chunks (id, document_id, filename, page, ordinal, text, vector) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            str(uuid.uuid4()),
                            chunk.document_id,
                            chunk.filename,
                            chunk.page,
                            chunk.ordinal,
                            chunk.text,
                            b"",
                        ),
                    )
            self._reindex()
        return record

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            with self._connection:
                cursor = self._connection.execute(
                    "DELETE FROM documents WHERE id = ?", (document_id,)
                )
                self._connection.execute(
                    "DELETE FROM chunks WHERE document_id = ?", (document_id,)
                )
            deleted = cursor.rowcount > 0
            self._reindex()
        return deleted

    def _reindex(self) -> None:
        """Refit IDF on the whole corpus and rewrite every vector."""
        rows = self._connection.execute(
            "SELECT id, document_id, filename, page, ordinal, text FROM chunks "
            "ORDER BY document_id, ordinal"
        ).fetchall()
        self._chunks = [
            StoredChunk(
                id=row["id"],
                document_id=row["document_id"],
                filename=row["filename"],
                page=row["page"],
                ordinal=row["ordinal"],
                text=row["text"],
            )
            for row in rows
        ]
        texts = [chunk.text for chunk in self._chunks]
        if texts:
            self.embedder.fit(texts)
            self._matrix = self.embedder.transform(texts)
        else:
            self._matrix = np.zeros((0, self.embedder.dim), dtype=np.float32)
        self._build_lexical_index()

        with self._connection:
            self._connection.executemany(
                "UPDATE chunks SET vector = ? WHERE id = ?",
                [
                    (self._matrix[index].astype(np.float32).tobytes(), chunk.id)
                    for index, chunk in enumerate(self._chunks)
                ],
            )
            self._connection.execute(
                "INSERT INTO meta (key, value) VALUES ('embedder', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (json.dumps(self.embedder.state()),),
            )

    def _build_lexical_index(self) -> None:
        self._term_counts = [Counter(tokenize(chunk.text)) for chunk in self._chunks]
        self._lengths = np.asarray(
            [sum(counts.values()) for counts in self._term_counts], dtype=np.float32
        )
        self._document_frequency = Counter()
        for counts in self._term_counts:
            self._document_frequency.update(counts.keys())
        self._avg_length = float(self._lengths.mean()) if len(self._lengths) else 0.0

    # ---------------------------------------------------------------- reads
    def list_documents(self) -> list[DocumentRecord]:
        rows = self._connection.execute(
            "SELECT id, filename, content_type, size_bytes, page_count, chunk_count, "
            "uploaded_at FROM documents ORDER BY uploaded_at DESC"
        ).fetchall()
        return [DocumentRecord(**dict(row)) for row in rows]

    def get_document(self, document_id: str) -> DocumentRecord | None:
        row = self._connection.execute(
            "SELECT id, filename, content_type, size_bytes, page_count, chunk_count, "
            "uploaded_at FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        return DocumentRecord(**dict(row)) if row else None

    def chunk_count(self) -> int:
        return len(self._chunks)

    def term_idf(self, term: str) -> float:
        """Public IDF for one term, used to weight question terms when answering."""
        return self._bm25_idf(term)

    def _bm25_idf(self, term: str) -> float:
        total = len(self._chunks)
        frequency = self._document_frequency.get(term, 0)
        return math.log(1.0 + (total - frequency + 0.5) / (frequency + 0.5))

    def _bm25(self, query_terms: list[str]) -> np.ndarray:
        scores = np.zeros(len(self._chunks), dtype=np.float32)
        if not self._chunks or self._avg_length == 0:
            return scores
        for term in query_terms:
            frequency = self._document_frequency.get(term)
            if not frequency:
                continue
            idf = self._bm25_idf(term)
            for index, counts in enumerate(self._term_counts):
                term_frequency = counts.get(term, 0)
                if not term_frequency:
                    continue
                length_ratio = self._lengths[index] / self._avg_length
                denominator = term_frequency + BM25_K1 * (1.0 - BM25_B + BM25_B * length_ratio)
                scores[index] += idf * (term_frequency * (BM25_K1 + 1.0)) / denominator
        return scores

    def _coverage(self, query_terms: list[str]) -> float:
        """Share of the question's weight that appears somewhere in the corpus.

        Only single words count: a bigram that never appears says nothing about
        whether the documents cover the question. An unseen word is weighted at
        the corpus's rarest known word, so one unknown word cannot veto a question
        whose other words are all present.
        """
        terms = {term for term in query_terms if " " not in term}
        if not terms:
            return 0.0
        known = {term for term in terms if self._document_frequency.get(term)}
        if not known:
            return 0.0
        ceiling = max(self._bm25_idf(term) for term in known)
        total = sum(
            self._bm25_idf(term) if term in known else ceiling for term in terms
        )
        matched = sum(self._bm25_idf(term) for term in known)
        return matched / total if total > 0 else 0.0

    def search(self, question: str, top_k: int = 5) -> tuple[list[Hit], float]:
        if not self._chunks:
            return [], 0.0
        terms = tokenize(question)
        if not terms:
            return [], 0.0

        lexical = self._bm25(terms)
        peak = float(lexical.max())
        lexical = lexical / peak if peak > 0 else lexical

        query_vector = self.embedder.embed_query(question)
        if query_vector.shape[0] == self._matrix.shape[1]:
            cosine = self._matrix @ query_vector
        else:
            cosine = np.zeros(len(self._chunks), dtype=np.float32)

        combined = BM25_WEIGHT * lexical + VECTOR_WEIGHT * cosine
        order = np.argsort(-combined)[: max(1, top_k)]
        hits = [
            Hit(
                chunk=self._chunks[index],
                score=float(combined[index]),
                bm25=float(lexical[index]),
                cosine=float(cosine[index]),
            )
            for index in order
            if combined[index] > 0
        ]
        return hits, self._coverage(terms)

    def neighbours(self, chunk: StoredChunk) -> list[StoredChunk]:
        return [
            other
            for other in self._chunks
            if other.document_id == chunk.document_id
            and abs(other.ordinal - chunk.ordinal) == 1
        ]
