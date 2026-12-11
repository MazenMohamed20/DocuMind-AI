from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from documind.api.routes.health import router as health_router
from documind.api.routes.rag import router as rag_router
from documind.core.config import settings
from documind.documents import ocr as ocr_backend
from documind.rag.pipeline import build_pipeline

STATIC_DIR = Path(__file__).resolve().parents[2] / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    app.state.pipeline = build_pipeline(settings)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    description="Upload documents, ask questions, get answers with sources.",
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
    lifespan=lifespan,
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index():
    page = STATIC_DIR / "index.html"
    if page.is_file():
        return FileResponse(page)
    return {
        "message": f"Welcome to {settings.APP_NAME}",
        "status": "running",
        "version": settings.APP_VERSION,
    }


@app.get("/api/v1/info", tags=["Info"])
async def info():
    pipeline = getattr(app.state, "pipeline", None)
    stats = pipeline.stats() if pipeline else {}
    ocr_ready, ocr_reason = ocr_backend.status()
    return {
        "message": f"Welcome to {settings.APP_NAME}",
        "status": "running",
        "version": settings.APP_VERSION,
        "embedding_backend": settings.EMBEDDING_BACKEND,
        "answer_model": settings.GEMINI_MODEL if settings.GEMINI_API_KEY else "extractive",
        "documents": stats.get("documents", 0),
        "chunks": stats.get("chunks", 0),
        "ocr": {"available": ocr_ready, "reason": ocr_reason},
        "indexing": "incremental",
    }


app.include_router(health_router, prefix="/api/v1/health", tags=["Health"])
app.include_router(rag_router, prefix="/api/v1", tags=["RAG"])
