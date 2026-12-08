import re

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.dto.chunk import ChunkData, FoundChunk
from app.models import Chunk, Document


class ChunkRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def replace_for_document(
        self, *, document_id: int, company: str, chunks: list[ChunkData]
    ) -> None:
        # удаляем старые куски документа (если были)
        await self._session.execute(delete(Chunk).where(Chunk.document_id == document_id))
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

    async def search(
        self, *, embedding: list[float], limit: int, company: str | None = None
    ) -> list[FoundChunk]:
        distance = Chunk.embedding.cosine_distance(
            embedding
        )  # 0 — совпадение, 2 — противоположность

        stmt = (
            select(Chunk, Document.filename, (1 - distance).label("score"))
            .join(Document, Chunk.document_id == Document.id)  # имя файла для источника
            .order_by(distance)  # сначала самые близкие
            .limit(limit)
        )
        if company is not None:
            stmt = stmt.where(Chunk.company == company)

        rows = await self._session.execute(stmt)
        return [
            FoundChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                company=chunk.company,
                page=chunk.page,
                section=chunk.section,
                text=chunk.text,
                score=float(score),
            )
            for chunk, filename, score in rows
        ]

    async def search_fulltext(
        self, *, query: str, limit: int, company: str | None = None
    ) -> list[FoundChunk]:
        words = re.findall(r"[^\W_]+", query.lower())  # только буквы и цифры
        if not words:
            return []
        ts_query = func.to_tsquery("simple", " | ".join(words))  # слова через OR
        rank = func.ts_rank(Chunk.search_vector, ts_query)

        stmt = (
            select(Chunk, Document.filename, rank.label("score"))
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.search_vector.op("@@")(ts_query))
            .order_by(rank.desc(), Chunk.id)
            .limit(limit)
        )
        if company is not None:
            stmt = stmt.where(Chunk.company == company)

        rows = await self._session.execute(stmt)
        return [
            FoundChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                company=chunk.company,
                page=chunk.page,
                section=chunk.section,
                text=chunk.text,
                score=float(score),
            )
            for chunk, filename, score in rows
        ]
