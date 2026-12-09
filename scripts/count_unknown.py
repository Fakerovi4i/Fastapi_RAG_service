import argparse
import asyncio
import json
from pathlib import Path

from app.clients.embeddings import LlamaEmbeddingsClient
from app.clients.reranker import LlamaRerankerClient
from app.core.config import settings
from app.db.session import session_factory
from app.repositories.chunk import ChunkRepository
from app.services.retriever import Retriever

TOP_K = 3


async def main(set_path: str, offtopic_path: str, hybrid: bool, rerank: bool) -> None:
    found = [
        json.loads(x) for x in Path(set_path).read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    offtopic = [
        x.strip() for x in Path(offtopic_path).read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    emb = LlamaEmbeddingsClient(settings.embeddings_base_url)
    reranker = LlamaRerankerClient(settings.reranker_base_url) if rerank else None

    async with session_factory() as session:
        retriever = Retriever(ChunkRepository(session), reranker, hybrid=hybrid)

        async def relevant(query: str, company: str | None) -> bool:
            [vec] = await emb.embed([query])
            result = await retriever.search(
                query=query, embedding=vec, limit=TOP_K, company=company
            )
            return result.relevant

        eaten = [i["query"] for i in found if not await relevant(i["query"], i["company"])]
        leaked = [q for q in offtopic if await relevant(q, None)]

    await emb.aclose()
    if reranker:
        await reranker.aclose()

    print(f"hybrid={hybrid} rerank={rerank}")
    print(f"найденных запросов с ответом «не знаю»: {len(eaten)} из {len(found)}")
    for q in eaten:
        print("  -", q)
    print(f"посторонних вопросов дошло до модели: {len(leaked)} из {len(offtopic)}")
    for q in leaked:
        print("  -", q)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("set_path")
    parser.add_argument("offtopic_path")
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.set_path, args.offtopic_path, args.hybrid, args.rerank))
