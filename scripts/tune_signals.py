import asyncio
import json
import sys
from pathlib import Path

from sqlalchemy import select

from app.clients.embeddings import LlamaEmbeddingsClient
from app.clients.reranker import LlamaRerankerClient
from app.core.config import settings
from app.db.session import session_factory
from app.dto.chunk import FoundChunk
from app.models import Chunk
from app.repositories.chunk import ChunkRepository
from app.services.ask import TOP_K
from app.services.hybrid_search import HybridSearch
from app.services.reranking import rerank
from app.services.retriever import CANDIDATES
from scripts.eval_retrieval import first_hit

THRESHOLDS = (-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0)


def quantiles(name: str, values: list[float]) -> None:
    v = sorted(values)
    n = len(v)
    print(
        f"{name:8s} n={n:3d} min={v[0]:6.2f} p10={v[n // 10]:6.2f} "
        f"med={v[n // 2]:6.2f} p90={v[n * 9 // 10]:6.2f} max={v[-1]:6.2f}"
    )


async def main(found_path: str, offtopic_path: str) -> None:
    items = [
        json.loads(x)
        for x in Path(found_path).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    offtopic = [
        x.strip() for x in Path(offtopic_path).read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    emb = LlamaEmbeddingsClient(settings.embeddings_base_url)
    rr = LlamaRerankerClient(settings.reranker_base_url)

    async with session_factory() as session:
        repo = ChunkRepository(session)
        companies = sorted((await session.scalars(select(Chunk.company).distinct())).all())
        hybrid = HybridSearch(repo, use_idf=True)

        async def top(query: str, company: str) -> list[FoundChunk]:
            [vec] = await emb.embed([query])
            cands = await hybrid.search(
                query=query, embedding=vec, limit=CANDIDATES, company=company
            )
            return await rerank(rr, query, cands, TOP_K)

        pos: list[float] = []
        for item in items:
            chunks = await top(item["query"], item["company"])
            if chunks and first_hit(chunks, item["quotes"]) is not None:
                pos.append(chunks[0].score)

        neg: list[float] = []
        for question in offtopic:
            for company in companies:
                chunks = await top(question, company)
                neg.append(chunks[0].score if chunks else -99.0)

    await emb.aclose()
    await rr.aclose()

    quantiles("ЕСТЬ", pos)
    quantiles("НЕТ", neg)
    print(f"\nНайденных запросов: {len(pos)} из {len(items)}; посторонних проверок: {len(neg)}")
    for t in THRESHOLDS:
        eaten = sum(s < t for s in pos)
        leaked = sum(s >= t for s in neg)
        print(f"порог {t:5.1f}: съедено {eaten}/{len(pos)}, дошло до модели {leaked}/{len(neg)}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
