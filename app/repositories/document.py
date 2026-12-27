from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Document


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, document_id: int) -> Document | None:
        return await self._session.get(Document, document_id)

    async def get_by_hash(self, company: str, content_hash: str) -> Document | None:
        stmt = select(Document).where(
            Document.company == company,
            Document.content_hash == content_hash,
        )
        return await self._session.scalar(stmt)

    async def add(
        self, *, company: str, filename: str, file_path: str, content_hash: str
    ) -> Document:
        document = Document(
            company=company,
            filename=filename,
            file_path=file_path,
            content_hash=content_hash,
        )
        self._session.add(document)
        await self._session.flush()
        return document

    async def get_for_company(self, document_id: int, company: str) -> Document | None:
        stmt = select(Document).where(Document.id == document_id, Document.company == company)
        return await self._session.scalar(stmt)
