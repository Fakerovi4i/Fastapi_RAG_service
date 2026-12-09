import hashlib
from pathlib import Path

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Document
from app.parsing.registry import PARSERS
from app.repositories.document import DocumentRepository
from app.storage.files import FileStorage
from app.worker.queue import IndexQueue


class UnsupportedFileTypeError(Exception):
    pass


class DocumentService:
    def __init__(
        self,
        session: AsyncSession,
        repo: DocumentRepository,
        storage: FileStorage,
        queue: IndexQueue,
    ) -> None:
        self._session = session
        self._repo = repo
        self._storage = storage
        self._queue = queue

    async def upload(self, *, company: str, filename: str, data: bytes) -> tuple[Document, bool]:
        extension = Path(filename).suffix.lower()
        if extension not in PARSERS:
            raise UnsupportedFileTypeError(extension)

        content_hash = hashlib.sha256(data).hexdigest()

        existing = await self._repo.get_by_hash(company, content_hash)
        if existing is not None:
            return existing, False

        file_path = await self._storage.save(data, f"{content_hash}{extension}")
        try:
            document = await self._repo.add(
                company=company,
                filename=filename,
                file_path=file_path,
                content_hash=content_hash,
            )
            await self._session.commit()
        except IntegrityError:
            await self._session.rollback()
            existing = await self._repo.get_by_hash(company, content_hash)
            # Можно сделать серез if except но так mypy не будет ругаться
            assert existing is not None
            return existing, False

        await self._queue.enqueue(document.id)
        return document, True

    async def get(self, document_id: int, company: str) -> Document | None:
        return await self._repo.get_for_company(document_id, company)
