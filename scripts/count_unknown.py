import argparse
import asyncio
import json
from pathlib import Path

from sqlalchemy import select

from app.clients.embeddings import LlamaEmbeddingsClient
from app.clients.reranker import LlamaRerankerClient
from app.core.config import settings
from app.db.session import session_factory
from app.models import Chunk
from app.repositories.chunk import ChunkRepository
from app.services.ask import TOP_K
from app.services.retriever import Retriever
from scripts.eval_retrieval import first_hit


async def main(set_path: str, offtopic_path: str, hybrid: bool, rerank: bool) -> None:
    items = [
        json.loads(x) for x in Path(set_path).read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    offtopic = [
        x.strip() for x in Path(offtopic_path).read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    emb = LlamaEmbeddingsClient(settings.embeddings_base_url)
    reranker = LlamaRerankerClient(settings.reranker_base_url) if rerank else None

    async with session_factory() as session:
        companies = sorted((await session.scalars(select(Chunk.company).distinct())).all())
        retriever = Retriever(ChunkRepository(session), reranker, hybrid=hybrid)

        async def search(query: str, company: str):  # type: ignore[no-untyped-def]
            [vec] = await emb.embed([query])
            return await retriever.search(query=query, embedding=vec, limit=TOP_K, company=company)

        found = 0
        eaten: list[str] = []
        for item in items:
            result = await search(item["query"], item["company"])
            if first_hit(result.chunks, item["quotes"]) is None:
                continue  # нужного куска нет в выдаче: это ошибка поиска, а не порога
            found += 1
            if not result.relevant:
                eaten.append(f"[{item['company']}] {item['query']}")

        # каждый посторонний вопрос задаём от имени каждой компании, как в сервисе
        leaked: list[str] = []
        for question in offtopic:
            for company in companies:
                if (await search(question, company)).relevant:
                    leaked.append(f"[{company}] {question}")

    await emb.aclose()
    if reranker:
        await reranker.aclose()

    print(f"hybrid={hybrid} rerank={rerank}")
    print(f"запросов {len(items)}, из них найдено в выдаче: {found}")
    print(f"«не знаю» среди найденных: {len(eaten)} из {found}")
    for line in eaten:
        print("  -", line)
    total = len(offtopic) * len(companies)
    print(f"посторонних дошло до модели: {len(leaked)} из {total} ({len(companies)} компаний)")
    for line in leaked:
        print("  -", line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("set_path")
    parser.add_argument("offtopic_path")
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.set_path, args.offtopic_path, args.hybrid, args.rerank))
