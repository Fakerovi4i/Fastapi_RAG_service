from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import session_factory

from fastapi import Depends

from app.worker.queue import IndexQueue

from app.repositories.document import DocumentRepository

from app.core.config import settings
from app.storage.files import FileStorage

from app.services.document import DocumentService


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
    queue: IndexQueue = Depends(get_index_queue)
) -> DocumentService:
    return DocumentService(session, repo, storage, queue)

