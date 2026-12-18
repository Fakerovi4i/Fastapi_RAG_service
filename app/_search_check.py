import asyncio
import sys

from app.clients.embeddings import LlamaEmbeddingsClient
from app.core.config import settings
from app.db.session import session_factory
from app.repositories.chunk import ChunkRepository


async def main(question: str, company: str | None = None) -> None:
    client = LlamaEmbeddingsClient(settings.embeddings_base_url)
    try:
        [vector] = await client.embed([question])  # один вопрос → один вектор
    finally:
        await client.aclose()

    async with session_factory() as session:
        found = await ChunkRepository(session).search(embedding=vector, limit=10, company=company)

    for f in found:
        print(f"{f.score:.3f} | {f.company} | {f.filename} | p.{f.page} | {f.text[:70]!r}")


asyncio.run(main(*sys.argv[1:]))  # аргументы из командной строки
