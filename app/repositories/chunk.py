import math
import re

from sqlalchemy import ColumnElement, Float, case, delete, func, literal, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.dto.chunk import ChunkData, FoundChunk
from app.models import Chunk, Document


def idf(n: int, df: int) -> float:
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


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

        # pgvector 0.8+: индекс продолжает поиск, пока не наберётся limit строк после фильтра
        await self._session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))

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

    async def search_fulltext_idf(
        self, *, query: str, limit: int, company: str | None = None
    ) -> list[FoundChunk]:
        words = list(dict.fromkeys(re.findall(r"[^\W_]+", query.lower())))  # без повторов
        if not words:
            return []
        match = {w: Chunk.search_vector.op("@@")(func.to_tsquery("simple", w)) for w in words}

        # N и df считаем по текущей таблице: новый документ учитывается сразу
        stats = select(func.count(), *[func.count().filter(m) for m in match.values()])
        if company is not None:
            stats = stats.where(Chunk.company == company)
        n, *dfs = (await self._session.execute(stats)).one()

        weights = {w: idf(n, df) for w, df in zip(words, dfs, strict=True) if df > 0}
        if not weights:
            return []

        score: ColumnElement[float] = literal(0.0, Float)
        for w, weight in weights.items():
            score = score + case((match[w], literal(weight, Float)), else_=0.0)

        ts_query = func.to_tsquery("simple", " | ".join(weights))
        stmt = (
            select(Chunk, Document.filename, score.label("score"))
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.search_vector.op("@@")(ts_query))
            .order_by(score.desc(), Chunk.id)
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
                score=float(s),
            )
            for chunk, filename, s in rows
        ]

    async def cosine_of(self, chunk_id: int, embedding: list[float]) -> float:
        """Косинусное сходство конкретного куска с вектором запроса."""
        score = await self._session.scalar(
            select(1 - Chunk.embedding.cosine_distance(embedding)).where(Chunk.id == chunk_id)
        )
        return float(score) if score is not None else 0.0

    async def query_coverage(self, *, query: str, chunk_id: int, company: str) -> float:
        """Какая доля слов запроса (с весом IDF) есть в куске. 1.0 — все слова на месте."""
        words = list(dict.fromkeys(re.findall(r"[^\W_]+", query.lower())))
        if not words:
            return 0.0
        match = {w: Chunk.search_vector.op("@@")(func.to_tsquery("simple", w)) for w in words}

        stats = select(func.count(), *[func.count().filter(m) for m in match.values()])
        stats = stats.where(Chunk.company == company)
        n, *dfs = (await self._session.execute(stats)).one()
        present = (
            await self._session.execute(select(*match.values()).where(Chunk.id == chunk_id))
        ).one()

        total = 0.0
        found = 0.0
        for df, here in zip(dfs, present, strict=True):
            # редкое слово весит больше, слова вне корпуса (df = 0) больше всего
            weight = idf(n, df)
            total += weight
            if here:
                found += weight
        return found / total
