"""Text embeddings.

The default backend is a hashed TF-IDF vectoriser written in numpy: no model
download, deterministic, and it works offline. Set EMBEDDING_BACKEND to
"sentence-transformers" to swap in a small neural encoder instead.

Both backends separate the two halves of the job, which is what makes indexing
incremental: `encode_raw` turns text into a vector that depends on that text
alone and is therefore safe to store forever, while `weight` applies the
corpus-wide IDF scaling that changes whenever documents are added or removed.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9\u0600-\u06FF]+")

STOPWORDS = {
    "a", "about", "an", "and", "any", "are", "as", "at", "be", "been", "being",
    "but", "by", "can", "could", "did", "do", "does", "done", "for", "from",
    "get", "got", "had", "has", "have", "how", "i", "if", "in", "into", "is",
    "it", "its", "just", "know", "like", "many", "may", "me", "might", "more",
    "most", "much", "must", "my", "need", "not", "of", "on", "or", "our",
    "please", "shall", "should", "some", "tell", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "to", "want", "was", "we",
    "were", "what", "when", "where", "which", "who", "will", "with", "would",
    "you", "your",
    "في", "من", "على", "عن", "الى", "إلى", "هو", "هي", "ما", "لا", "و",
}


PREFIX_LENGTH = 4


def tokenize(text: str) -> list[str]:
    """Words, word bigrams, and 4-character prefixes.

    The prefixes act as a cheap stemmer: "cancel", "cancellation" and "cancelled"
    all share one, so a question still finds a chunk that uses another form of
    the word. The cost is a little precision on unrelated words that start alike.
    """
    words = [
        word
        for word in TOKEN_RE.findall(text.lower())
        if len(word) > 1 and word not in STOPWORDS
    ]
    prefixes = [word[:PREFIX_LENGTH] for word in words if len(word) > PREFIX_LENGTH]
    # 4-letter prefixes already cover short words; keep them as they are.
    bigrams = [f"{first} {second}" for first, second in zip(words, words[1:])]
    return words + prefixes + bigrams


def _bucket(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % dim, (1.0 if (value >> 63) & 1 else -1.0)


class HashedTfidfEmbedder:
    """Signed feature hashing + IDF weighting, L2-normalised.

    Documents and queries land in the same space, so cosine similarity is a
    dot product between unit vectors.
    """

    name = "hashed-tfidf"

    def __init__(self, dim: int = 4096) -> None:
        self.dim = dim
        self.idf = np.ones(dim, dtype=np.float32)

    # ------------------------------------------------------- incremental API
    def encode_raw(self, texts: list[str]) -> np.ndarray:
        """Term-frequency vectors: no IDF, no normalisation, corpus-independent."""
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            vector = matrix[row]
            for token, count in Counter(tokenize(text)).items():
                index, sign = _bucket(token, self.dim)
                vector[index] += sign * (1.0 + math.log(count))
        return matrix

    def fit_from_vectors(self, matrix: np.ndarray) -> "HashedTfidfEmbedder":
        """Refit IDF from raw vectors, without re-tokenising a single document."""
        if matrix.size == 0:
            self.idf = np.ones(self.dim, dtype=np.float32)
            return self
        document_frequency = (matrix != 0).sum(axis=0).astype(np.float32)
        total = float(matrix.shape[0])
        self.idf = (np.log((1.0 + total) / (1.0 + document_frequency)) + 1.0).astype(np.float32)
        return self

    def weight(self, matrix: np.ndarray) -> np.ndarray:
        """Apply the current IDF and L2-normalise each row."""
        if matrix.size == 0:
            return np.zeros((matrix.shape[0], self.dim), dtype=np.float32)
        weighted = matrix * self.idf
        norms = np.linalg.norm(weighted, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (weighted / norms).astype(np.float32)

    # ----------------------------------------------------------- batch API
    def fit(self, texts: list[str]) -> "HashedTfidfEmbedder":
        return self.fit_from_vectors(self.encode_raw(texts))

    def transform(self, texts: list[str]) -> np.ndarray:
        return self.weight(self.encode_raw(texts))

    def embed_query(self, text: str) -> np.ndarray:
        return self.weight(self.encode_raw([text]))[0]

    def state(self) -> dict:
        return {"kind": self.name, "dim": self.dim, "idf": self.idf.tolist()}

    def load_state(self, state: dict) -> None:
        self.dim = int(state.get("dim", self.dim))
        idf = np.asarray(state.get("idf", []), dtype=np.float32)
        if idf.size == self.dim:
            self.idf = idf


class SentenceTransformerEmbedder:
    """Optional neural encoder. Needs `pip install sentence-transformers`.

    Its vectors already encode the meaning of one text on their own, so there is
    no corpus-wide fitting step: `fit_from_vectors` is a no-op and `weight` keeps
    the rows as they are.
    """

    name = "sentence-transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "EMBEDDING_BACKEND=sentence-transformers needs the sentence-transformers "
                "package: pip install sentence-transformers"
            ) from error
        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.idf = np.ones(1, dtype=np.float32)

    def encode_raw(self, texts: list[str]) -> np.ndarray:
        encoded = self.model.encode(list(texts), normalize_embeddings=True)
        return np.asarray(encoded, dtype=np.float32)

    def fit_from_vectors(self, matrix: np.ndarray) -> "SentenceTransformerEmbedder":
        return self

    def weight(self, matrix: np.ndarray) -> np.ndarray:
        return np.asarray(matrix, dtype=np.float32)

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        return self.encode_raw(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self.encode_raw([text])[0]

    def state(self) -> dict:
        return {"kind": self.name, "dim": self.dim}

    def load_state(self, state: dict) -> None:
        self.dim = int(state.get("dim", self.dim))


def build_embedder(backend: str, dim: int = 4096, model: str = "all-MiniLM-L6-v2"):
    backend = (backend or "hashed-tfidf").strip().lower()
    if backend in {"hashed-tfidf", "hashed", "tfidf", "default"}:
        return HashedTfidfEmbedder(dim=dim)
    if backend in {"sentence-transformers", "st", "minilm"}:
        return SentenceTransformerEmbedder(model_name=model)
    raise ValueError(f"Unknown EMBEDDING_BACKEND: {backend}")
