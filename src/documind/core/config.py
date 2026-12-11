from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, every value overridable from the environment or a .env file."""

    APP_NAME: str = "DocuMind AI"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = False

    # Where uploads and the index live.
    DATA_DIR: Path = Path("data")
    MAX_UPLOAD_MB: int = 20

    # Chunking.
    CHUNK_SIZE: int = 900
    CHUNK_OVERLAP: int = 150

    # OCR for scanned pages and images. Needs requirements-ocr.txt; without it a
    # scan is reported as unreadable instead of being indexed as blank pages.
    OCR_ENABLED: bool = True
    OCR_MIN_CHARS: int = 24  # a PDF page with less text than this is treated as a scan
    OCR_DPI: int = 200  # rendering resolution handed to the recogniser
    OCR_MAX_PAGES: int = 60  # cap per file, so one huge scan cannot hang an upload

    # Retrieval.
    TOP_K: int = 5
    MIN_COVERAGE: float = 0.3

    # Embeddings: "hashed-tfidf" (default, no download) or "sentence-transformers".
    EMBEDDING_BACKEND: str = "hashed-tfidf"
    EMBEDDING_DIM: int = 4096
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Optional answer model. Empty means the built-in extractive answerer is used.
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def uploads_dir(self) -> Path:
        return self.DATA_DIR / "uploads"

    @property
    def index_dir(self) -> Path:
        return self.DATA_DIR / "index"

    @property
    def db_path(self) -> Path:
        return self.index_dir / "documind.sqlite3"


settings = Settings()
