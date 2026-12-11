"""The RAG pipeline: ingest a document, then answer questions from it with sources."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from documind.core.config import Settings, settings as default_settings
from documind.documents.loader import Chunk, chunk_pages, load_pages
from documind.rag.embeddings import build_embedder, tokenize
from documind.rag.store import DocumentStore, StoredChunk

NO_ANSWER = (
    "I could not find this in the uploaded documents. Try rephrasing the question, "
    "or upload the document that covers it."
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?\u061f\u3002])\s+|\n+")


@dataclass
class Source:
    marker: int
    document: str
    page: int | None
    chunk_id: str
    score: float
    bm25: float
    vector: float
    text: str

    def as_dict(self) -> dict:
        return {
            "marker": self.marker,
            "document": self.document,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "score": round(self.score, 4),
            "bm25": round(self.bm25, 4),
            "vector": round(self.vector, 4),
            "text": self.text,
        }


@dataclass
class Answer:
    question: str
    answer: str
    found: bool
    mode: str
    took_ms: int
    sources: list[Source] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "found": self.found,
            "mode": self.mode,
            "took_ms": self.took_ms,
            "sources": [source.as_dict() for source in self.sources],
        }


def build_pipeline(config: Settings | None = None) -> "RagPipeline":
    config = config or default_settings
    embedder = build_embedder(config.EMBEDDING_BACKEND, config.EMBEDDING_DIM, config.EMBEDDING_MODEL)
    store = DocumentStore(config.db_path, embedder)
    return RagPipeline(store, embedder, config)


class RagPipeline:
    def __init__(self, store: DocumentStore, embedder, config: Settings | None = None) -> None:
        self.store = store
        self.embedder = embedder
        self.config = config or default_settings

    # ---------------------------------------------------------------- ingest
    def ingest(self, filename: str, data: bytes, content_type: str = "") -> dict:
        if not data:
            raise ValueError("the uploaded file is empty")
        limit = self.config.MAX_UPLOAD_MB * 1024 * 1024
        if len(data) > limit:
            raise ValueError(f"file is larger than the {self.config.MAX_UPLOAD_MB} MB limit")

        started = time.perf_counter()
        pages = load_pages(
            filename,
            data,
            ocr=self.config.OCR_ENABLED,
            ocr_min_chars=self.config.OCR_MIN_CHARS,
            ocr_dpi=self.config.OCR_DPI,
            ocr_max_pages=self.config.OCR_MAX_PAGES,
        )
        document_id = uuid.uuid4().hex[:12]
        chunks = chunk_pages(
            document_id=document_id,
            filename=filename,
            pages=pages,
            size=self.config.CHUNK_SIZE,
            overlap=self.config.CHUNK_OVERLAP,
        )
        record = self.store.add_document(
            filename=filename,
            content_type=content_type,
            size_bytes=len(data),
            page_count=len(pages),
            chunks=chunks,
            ocr_pages=sum(1 for page in pages if page.ocr),
        )
        return {
            "document": record.as_dict(),
            "preview": chunks[0].text[:400] if chunks else "",
            "took_ms": int((time.perf_counter() - started) * 1000),
        }

    # ----------------------------------------------------------------- index
    def stats(self) -> dict:
        """What is indexed right now, and how the index is kept up to date."""
        stats = self.store.stats()
        stats["chunk_size"] = self.config.CHUNK_SIZE
        stats["chunk_overlap"] = self.config.CHUNK_OVERLAP
        stats["indexing"] = "incremental"
        return stats

    def rebuild_index(self) -> dict:
        """Re-encode every chunk. Not needed for ordinary uploads or deletions."""
        started = time.perf_counter()
        chunks = self.store.rebuild()
        return {
            "rebuilt": True,
            "chunks": chunks,
            "took_ms": int((time.perf_counter() - started) * 1000),
        }

    # ------------------------------------------------------------------ ask
    def ask(self, question: str, top_k: int | None = None) -> Answer:
        question = (question or "").strip()
        if not question:
            raise ValueError("question is empty")
        started = time.perf_counter()

        top_k = top_k or self.config.TOP_K
        hits, coverage = self.store.search(question, top_k=top_k)
        if hits:
            # Drop the tail of the ranking: those chunks share a word or two and
            # only add noise to the sources list.
            floor = hits[0].score * 0.15
            hits = [hit for hit in hits if hit.score >= floor]

        if not hits or coverage < self.config.MIN_COVERAGE:
            return Answer(
                question=question,
                answer=NO_ANSWER,
                found=False,
                mode="retrieval",
                took_ms=int((time.perf_counter() - started) * 1000),
            )

        sources = self._sources(hits)
        mode = "extractive"
        text = self._extractive_answer(question, sources)

        if self.config.GEMINI_API_KEY:
            generated = self._gemini_answer(question, sources)
            if generated:
                text, mode = generated, f"gemini:{self.config.GEMINI_MODEL}"

        return Answer(
            question=question,
            answer=text,
            found=True,
            mode=mode,
            took_ms=int((time.perf_counter() - started) * 1000),
            sources=sources,
        )

    @staticmethod
    def _sources(hits: list) -> list[Source]:
        return [
            Source(
                marker=index,
                document=hit.chunk.filename,
                page=hit.chunk.page,
                chunk_id=hit.chunk.id,
                score=hit.score,
                bm25=hit.bm25,
                vector=hit.cosine,
                text=hit.chunk.text,
            )
            for index, hit in enumerate(hits, start=1)
        ]

    def _extractive_answer(self, question: str, sources: list[Source]) -> str:
        """Answer with the sentences from the retrieved chunks that best match the question."""
        terms = set(tokenize(question))
        idf = {term: self.store.term_idf(term) for term in terms}
        scored: list[tuple[float, int, int, str]] = []
        seen: list[set[str]] = []
        seen_text: list[str] = []

        for source in sources:
            for position, sentence in enumerate(_SENTENCE_SPLIT.split(source.text)):
                sentence = sentence.strip()
                if len(sentence) < 25 or not sentence[:1].isupper():
                    continue  # a fragment cut off at a chunk boundary
                words = tokenize(sentence)
                if len(words) < 5:
                    continue  # a heading or a title, not an answer
                matched = terms & set(words)
                if not matched:
                    continue
                word_set = set(words)
                flat = " ".join(word_set)
                # Chunks overlap, so the same sentence often arrives twice, sometimes
                # truncated at the chunk edge.
                if any(len(word_set & previous) / max(1, len(word_set | previous)) > 0.8 for previous in seen):
                    continue
                if any(flat.startswith(other) or other.startswith(flat) for other in seen_text):
                    continue
                seen.append(word_set)
                seen_text.append(flat)
                weight = sum(idf[term] for term in matched)  # rare terms count for more
                score = weight / (len(words) ** 0.5)
                score *= 1.0 + (source.score * 0.5)  # favour the better-ranked chunk
                scored.append((score, source.marker, position, sentence))

        if not scored:
            lead = sources[0]
            opening = _SENTENCE_SPLIT.split(lead.text)[0].strip()
            return f"{opening} [{lead.marker}]"

        scored.sort(key=lambda item: -item[0])
        best = scored[0][0]
        kept = [item for item in scored if item[0] >= best * 0.7][:3]
        picked = sorted(kept, key=lambda item: -item[0])  # strongest sentence leads
        sentences = [f"{sentence} [{marker}]" for _, marker, _, sentence in picked]
        return " ".join(sentences)

    def _gemini_answer(self, question: str, sources: list[Source]) -> str | None:
        """Ask an LLM to answer from the retrieved context. Returns None on any failure."""
        import httpx

        context = "\n\n".join(
            f"[{source.marker}] {source.document}"
            + (f", page {source.page}" if source.page else "")
            + f"\n{source.text}"
            for source in sources
        )
        prompt = (
            "Answer the question using only the numbered context below. "
            "Cite the context you used as [1], [2] and so on. "
            "If the context does not contain the answer, say so plainly.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.config.GEMINI_MODEL}:generateContent"
        )
        try:
            response = httpx.post(
                url,
                headers={"x-goog-api-key": self.config.GEMINI_API_KEY},
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=30.0,
            )
            response.raise_for_status()
            payload = response.json()
            candidates = payload.get("candidates") or []
            if not candidates:
                return None
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(part.get("text", "") for part in parts).strip()
            return text or None
        except Exception:
            return None
