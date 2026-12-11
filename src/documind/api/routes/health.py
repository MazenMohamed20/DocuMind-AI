from documind.core.config import settings

from fastapi import APIRouter

router = APIRouter()

@router.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "application": settings.APP_NAME
    }