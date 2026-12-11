from fastapi import FastAPI

from documind.core.config import settings
from documind.api.routes.health import router as health_router


app = FastAPI(
    title=settings.APP_NAME,
    description="AI-powered Document Intelligence API",
    version=settings.APP_VERSION,
    debug=settings.DEBUG
)


@app.get("/")
async def root():
    return {
        "message": f"Welcome to {settings.APP_NAME}",
        "status": "running",
        "version": settings.APP_VERSION
    }

app.include_router(
    health_router, 
    prefix="/api/v1/health",
    tags=["Health"])