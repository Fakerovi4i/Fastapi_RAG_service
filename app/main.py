from fastapi import FastAPI

from app.api.health import router as health_router
from app.core.config import settings

from app.api.documents import router as documents_router

app = FastAPI(title=settings.app_name)
app.include_router(health_router)
app.include_router(documents_router)