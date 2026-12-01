from fastapi import FastAPI

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from app.worker.broker import broker
from app.api.health import router as health_router
from app.core.config import settings

from app.api.documents import router as documents_router

@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await broker.startup()
    yield
    await broker.shutdown()



app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(health_router)
app.include_router(documents_router)
