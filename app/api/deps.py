from collections.abc import AsyncIterator

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.clients.embeddings import EmbeddingsClient
from app.clients.llm import LLMClient
from app.clients.reranker import RerankerClient
from app.core.config import settings
from app.db.session import session_factory
from app.repositories.chunk import ChunkRepository
from app.repositories.document import DocumentRepository
from app.services.ask import AskService
from app.services.document import DocumentService
from app.services.retriever import Retriever
from app.storage.files import FileStorage
from app.worker.queue import IndexQueue


async def get_session() -> AsyncIterator[AsyncSession]:
    async with session_factory() as session:
        yield session


def get_document_repository(
    session: AsyncSession = Depends(get_session),
) -> DocumentRepository:
    return DocumentRepository(session)


def get_file_storage() -> FileStorage:
    return FileStorage(settings.uploads_dir)


def get_index_queue() -> IndexQueue:
    return IndexQueue()


def get_document_service(
    session: AsyncSession = Depends(get_session),
    repo: DocumentRepository = Depends(get_document_repository),
    storage: FileStorage = Depends(get_file_storage),
    queue: IndexQueue = Depends(get_index_queue),
) -> DocumentService:
    return DocumentService(session, repo, storage, queue)


def get_embeddings_client(request: Request) -> EmbeddingsClient:
    return request.app.state.embeddings


def get_llm_client(request: Request) -> LLMClient:
    return request.app.state.llm


def get_chunk_repository(session: AsyncSession = Depends(get_session)) -> ChunkRepository:
    return ChunkRepository(session)


def get_reranker(request: Request) -> RerankerClient | None:
    return request.app.state.reranker


def get_retriever(
    chunks: ChunkRepository = Depends(get_chunk_repository),
    reranker: RerankerClient | None = Depends(get_reranker),
) -> Retriever:
    return Retriever(chunks, reranker, hybrid=settings.hybrid_enabled)


def get_ask_service(
    retriever: Retriever = Depends(get_retriever),
    embeddings: EmbeddingsClient = Depends(get_embeddings_client),
    llm: LLMClient = Depends(get_llm_client),
) -> AskService:
    return AskService(retriever, embeddings, llm)
