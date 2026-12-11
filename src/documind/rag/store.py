"""SQLite-backed store for documents and chunks, with a hybrid retrieval index.

Two signals are combined at query time:

* BM25 over the chunk text, which is exact and strong on rare terms;
* cosine similarity between hashed TF-IDF vectors, which is smoother and
  survives paraphrasing and word-form differences.

The blend is a plain weighted sum, and the query also reports its *coverage*:
how much of the question's weight actually appears anywhere in the corpus. A
question the documents never discuss scores low coverage and is refused instead
of answered from the nearest neighbour.

Indexing is incremental. Each chunk's raw term-frequency vector is written once
and never rewritten, because it depends on that chunk alone. The IDF weighting
that depends on the whole corpus is applied in memory and refreshed lazily after
a change, so adding a document embeds only its own chunks and deleting one
touches only its own rows.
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

# Stored vectors are raw term frequencies. The marker lets a database written by
# an older version be noticed and rebuilt once, instead of scoring nonsense.
VECTOR_FORMAT = "raw-tf-v1"


@dataclass
class DocumentRecord:
    id: str
    filename: str
    content_type: str
    size_bytes: int
    page_count: int
    chunk_count: int
    uploaded_at: str
    ocr_pages: int = 0

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "content_type": self.content_type,
            "size_bytes": self.size_bytes,
            "page_count": self.page_count,
            "chunk_count": self.chunk_count,
            "uploaded_at": self.uploaded_at,
            "ocr_pages": self.ocr_pages,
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
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._create_schema()
        self._chunks: list[StoredChunk] = []
        self._raw = np.zeros((0, embedder.dim), dtype=np.float32)
        self._matrix = np.zeros((0, embedder.dim), dtype=np.float32)
        self._vectors_dirty = False
        self._term_counts: list[Counter] = []
        self._lengths: np.ndarray = np.zeros(0, dtype=np.float32)
        self._document_frequency: Counter = Counter()
        self._avg_length = 0.0
        self._total_length = 0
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
                    uploaded_at TEXT NOT NULL,
                    ocr_pages INTEGER NOT NULL DEFAULT 0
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
            columns = {
                row[1] for row in self._connection.execute("PRAGMA table_info(documents)")
            }
            if "ocr_pages" not in columns:  # databases written before OCR existed
                self._connection.execute(
                    "ALTER TABLE documents ADD COLUMN ocr_pages INTEGER NOT NULL DEFAULT 0"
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
        self._build_lexical_index()

        meta = {
            row["key"]: row["value"]
            for row in self._connection.execute("SELECT key, value FROM meta")
        }
        if meta.get("embedder"):
            try:
                self.embedder.load_state(json.loads(meta["embedder"]))
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

        expected = self.embedder.dim * 4
        usable = bool(rows) and all(len(row["vector"]) == expected for row in rows)
        if rows and (meta.get("vector_format") != VECTOR_FORMAT or not usable):
            # Written by an older version, or with another embedding width:
            # re-encode once, from the text that is already stored.
            self.rebuild()
            return

        if rows:
            self._raw = np.vstack(
                [np.frombuffer(row["vector"], dtype=np.float32) for row in rows]
            )
        else:
            self._raw = np.zeros((0, self.embedder.dim), dtype=np.float32)
        self._vectors_dirty = True
        self._refresh_vectors()

    # ------------------------------------------------------------- mutations
    def add_document(
        self,
        filename: str,
        content_type: str,
        size_bytes: int,
        page_count: int,
        chunks: list[Chunk],
        ocr_pages: int = 0,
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
            ocr_pages=ocr_pages,
        )
        # Only the new chunks are encoded: nothing already indexed is touched.
        vectors = self.embedder.encode_raw([chunk.text for chunk in chunks])
        ids = [uuid.uuid4().hex for _ in chunks]

        with self._lock:
            with self._connection:
                self._connection.execute(
                    "INSERT INTO documents (id, filename, content_type, size_bytes, "
                    "page_count, chunk_count, uploaded_at, ocr_pages) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        record.id,
                        record.filename,
                        record.content_type,
                        record.size_bytes,
                        record.page_count,
                        record.chunk_count,
                        record.uploaded_at,
                        record.ocr_pages,
                    ),
                )
                self._connection.executemany(
                    "INSERT INTO chunks (id, document_id, filename, page, ordinal, text, vector) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            ids[index],
                            chunk.document_id,
                            chunk.filename,
                            chunk.page,
                            chunk.ordinal,
                            chunk.text,
                            vectors[index].tobytes(),
                        )
                        for index, chunk in enumerate(chunks)
                    ],
                )
                self._connection.execute(
                    "INSERT INTO meta (key, value) VALUES ('vector_format', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (VECTOR_FORMAT,),
                )
                self._connection.execute(
                    "INSERT INTO meta (key, value) VALUES ('embedder', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (json.dumps(self.embedder.state()),),
                )

            self._chunks.extend(
                StoredChunk(
                    id=ids[index],
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page=chunk.page,
                    ordinal=chunk.ordinal,
                    text=chunk.text,
                )
                for index, chunk in enumerate(chunks)
            )
            self._raw = (
                vectors if self._raw.size == 0 else np.vstack([self._raw, vectors])
            )
            for chunk in chunks:
                self._append_lexical(chunk.text)
            self._vectors_dirty = True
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
            if cursor.rowcount <= 0:
                return False
            keep = [
                index
                for index, chunk in enumerate(self._chunks)
                if chunk.document_id != document_id
            ]
            dropped = [counts for index, counts in enumerate(self._term_counts) if index not in keep]
            for counts in dropped:
                self._document_frequency.subtract(counts.keys())
                self._total_length -= sum(counts.values())
            self._document_frequency = Counter(
                {term: count for term, count in self._document_frequency.items() if count > 0}
            )
            self._chunks = [self._chunks[index] for index in keep]
            self._term_counts = [self._term_counts[index] for index in keep]
            self._raw = self._raw[keep] if keep else np.zeros((0, self.embedder.dim), dtype=np.float32)
            self._rebuild_lengths()
            self._vectors_dirty = True
        return True

    def rebuild(self) -> int:
        """Re-encode every chunk from its stored text. Returns the chunk count.

        Only needed after the embedding backend or its width changes; ordinary
        uploads and deletions never call it.
        """
        with self._lock:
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
            self._build_lexical_index()
            texts = [chunk.text for chunk in self._chunks]
            self._raw = (
                self.embedder.encode_raw(texts)
                if texts
                else np.zeros((0, self.embedder.dim), dtype=np.float32)
            )
            self._vectors_dirty = True
            self._refresh_vectors()
            with self._connection:
                self._connection.executemany(
                    "UPDATE chunks SET vector = ? WHERE id = ?",
                    [
                        (self._raw[index].astype(np.float32).tobytes(), chunk.id)
                        for index, chunk in enumerate(self._chunks)
                    ],
                )
                self._connection.executemany(
                    "INSERT INTO meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    [
                        ("vector_format", VECTOR_FORMAT),
                        ("embedder", json.dumps(self.embedder.state())),
                    ],
                )
            return len(self._chunks)

    # --------------------------------------------------------------- vectors
    def _refresh_vectors(self) -> None:
        """Re-apply IDF to the in-memory matrix. No text is re-read or re-encoded."""
        if not self._vectors_dirty:
            return
        self.embedder.fit_from_vectors(self._raw)
        self._matrix = self.embedder.weight(self._raw)
        self._vectors_dirty = False

    # --------------------------------------------------------------- lexical
    def _build_lexical_index(self) -> None:
        self._term_counts = [Counter(tokenize(chunk.text)) for chunk in self._chunks]
        self._document_frequency = Counter()
        for counts in self._term_counts:
            self._document_frequency.update(counts.keys())
        self._rebuild_lengths()

    def _append_lexical(self, text: str) -> None:
        counts = Counter(tokenize(text))
        self._term_counts.append(counts)
        self._document_frequency.update(counts.keys())
        self._total_length += sum(counts.values())
        self._lengths = np.append(self._lengths, np.float32(sum(counts.values())))
        self._avg_length = self._total_length / len(self._lengths) if len(self._lengths) else 0.0

    def _rebuild_lengths(self) -> None:
        self._lengths = np.asarray(
            [sum(counts.values()) for counts in self._term_counts], dtype=np.float32
        )
        self._total_length = int(self._lengths.sum())
        self._avg_length = (
            float(self._lengths.mean()) if len(self._lengths) else 0.0
        )

    # ---------------------------------------------------------------- reads
    _DOCUMENT_COLUMNS = (
        "id, filename, content_type, size_bytes, page_count, chunk_count, "
        "uploaded_at, ocr_pages"
    )

    def list_documents(self) -> list[DocumentRecord]:
        rows = self._connection.execute(
            f"SELECT {self._DOCUMENT_COLUMNS} FROM documents ORDER BY uploaded_at DESC"
        ).fetchall()
        return [DocumentRecord(**dict(row)) for row in rows]

    def get_document(self, document_id: str) -> DocumentRecord | None:
        row = self._connection.execute(
            f"SELECT {self._DOCUMENT_COLUMNS} FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        return DocumentRecord(**dict(row)) if row else None

    def chunk_count(self) -> int:
        return len(self._chunks)

    def stats(self) -> dict:
        documents = self.list_documents()
        return {
            "documents": len(documents),
            "chunks": len(self._chunks),
            "ocr_pages": sum(document.ocr_pages for document in documents),
            "embedding_backend": self.embedder.name,
            "embedding_dim": int(self.embedder.dim),
            "average_chunk_terms": round(self._avg_length, 1),
            "database_mb": round(self.db_path.stat().st_size / 1_000_000, 2)
            if self.db_path.exists()
            else 0.0,
            "vectors_pending_refresh": self._vectors_dirty,
            "last_upload_at": documents[0].uploaded_at if documents else None,
        }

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
        with self._lock:
            if not self._chunks:
                return [], 0.0
            terms = tokenize(question)
            if not terms:
                return [], 0.0
            self._refresh_vectors()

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
