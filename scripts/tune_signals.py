import asyncio
import json
import sys
from pathlib import Path

from app.clients.embeddings import LlamaEmbeddingsClient
from app.clients.reranker import LlamaRerankerClient
from app.core.config import settings
from app.db.session import session_factory
from app.repositories.chunk import ChunkRepository
from app.services.hybrid_search import HybridSearch
from app.services.reranking import rerank

CANDIDATES = 30


def show(name: str, rows: list[dict[str, float]]) -> None:
    for key in ("cos", "idf", "rerank"):
        v = sorted(r[key] for r in rows)
        n = len(v)
        print(
            f"{name:8s}{key:7s} min={v[0]:7.2f} p10={v[n // 10]:7.2f} "
            f"med={v[n // 2]:7.2f} p90={v[n * 9 // 10]:7.2f} max={v[-1]:7.2f}"
        )


async def main(found_path: str, offtopic_path: str) -> None:
    found = [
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
        hybrid = HybridSearch(repo, use_idf=True)

        async def signals(query: str, company: str | None) -> dict[str, float]:
            [vec] = await emb.embed([query])
            cos = await repo.search(embedding=vec, limit=1, company=company)
            idf = await repo.search_fulltext_idf(query=query, limit=1, company=company)
            cands = await hybrid.search(
                query=query, embedding=vec, limit=CANDIDATES, company=company
            )
            top = await rerank(rr, query, cands, 1)
            return {
                "cos": cos[0].score if cos else 0.0,
                "idf": idf[0].score if idf else 0.0,
                "rerank": top[0].score if top else -99.0,
            }

        pos = [await signals(i["query"], i["company"]) for i in found]
        neg = [await signals(q, None) for q in offtopic]

    await emb.aclose()
    await rr.aclose()
    show("ЕСТЬ", pos)
    show("НЕТ", neg)
    for t in (-1.0, -0.5, 0.0, 0.5, 1.0):
        lost = sum(r["rerank"] < t for r in pos)
        leaked = sum(r["rerank"] >= t for r in neg)
        print(
            f"порог {t:5.1f}: найденных съедено {lost}/{len(pos)},"
            f" посторонних дошло {leaked}/{len(neg)}"
        )
    print("\nЕСТЬ с cos < 0.55:", sum(r["cos"] < 0.55 for r in pos), "из", len(pos))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
