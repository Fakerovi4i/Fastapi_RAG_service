import asyncio

from sqlalchemy import select, text

from app.db.session import session_factory
from app.models import Chunk
from app.repositories.chunk import ChunkRepository

COMPANIES = [
    "Aventro Motors",
    "Cendara University",
    "CloudWay-24",
    "Velvera Technologies",
    "ZX Bank",
]


async def main() -> None:
    async with session_factory() as s:
        await s.execute(text("SET enable_seqscan = off"))  # заставляем идти через индекс
        # вектор из ZX Bank, ищем среди чужих компаний: худший случай для фильтра
        embedding = await s.scalar(
            select(Chunk.embedding).where(Chunk.company == "ZX Bank").limit(1)
        )
        if embedding is None:
            raise SystemExit("В ZX Bank нет кусков: загрузи корпус")
        vec = list(embedding)
        repo = ChunkRepository(s)
        for company in COMPANIES:
            found = await repo.search(embedding=vec, limit=30, company=company)
            print(company, len(found))


asyncio.run(main())
