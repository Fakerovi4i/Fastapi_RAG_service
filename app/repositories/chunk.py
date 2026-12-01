from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.dto.chunk import ChunkData
from app.models import Chunk


class ChunkRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def replace_for_document(
        self, *, document_id: int, company: str, chunks: list[ChunkData]
    ) -> None:
        # удаляем старые куски документа (если были)
        await self._session.execute(
            delete(Chunk).where(Chunk.document_id == document_id)
        )
        self._session.add_all(
            Chunk(
                document_id=document_id,
                company=company,
                chunk_index=c.chunk_index,
                text=c.text,
                page=c.page,
                section=c.section,
                embedding=c.embedding,
            )
            for c in chunks
        )
        # отправляем SQL в БД, но НЕ коммитим
        await self._session.flush()