from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.ask import router as ask_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.clients.embeddings import LlamaEmbeddingsClient
from app.clients.llm import LlamaLLMClient
from app.clients.reranker import LlamaRerankerClient
from app.core.config import settings
from app.worker.broker import broker


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await broker.startup()
    app.state.embeddings = LlamaEmbeddingsClient(settings.embeddings_base_url)
    app.state.llm = LlamaLLMClient(settings.llm_base_url)
    app.state.reranker = (
        LlamaRerankerClient(settings.reranker_base_url) if settings.reranker_enabled else None
    )
    yield
    if app.state.reranker is not None:
        await app.state.reranker.aclose()
    await app.state.llm.aclose()
    await app.state.embeddings.aclose()
    await broker.shutdown()


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(health_router)
app.include_router(documents_router)
app.include_router(ask_router)
