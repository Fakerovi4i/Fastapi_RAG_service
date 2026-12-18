from app.clients.reranker import RerankerClient
from app.dto.ask import Retrieval
from app.repositories.chunk import ChunkRepository
from app.services.hybrid_search import HybridSearch
from app.services.reranking import rerank

CANDIDATES = 30  # сколько кусков достаём, если дальше работает реранкер
COSINE_THRESHOLD = 0.55  # реранкер выключен
RERANK_THRESHOLD = 1.0  # реранкер уверен (коды, имена, телефоны)
COVER_THRESHOLD = 0.55  # или слова запроса есть в куске (короткие запросы своими словами)


class Retriever:
    """Собирает поиск по флагам: векторы, гибрид, реранкер."""

    def __init__(
        self,
        chunks: ChunkRepository,
        reranker: RerankerClient | None = None,
        *,
        hybrid: bool = False,
    ) -> None:
        self._chunks = chunks
        self._reranker = reranker  # None — реранкер выключен
        self._hybrid = HybridSearch(chunks, use_idf=True) if hybrid else None

    async def search(
        self, *, query: str, embedding: list[float], limit: int, company: str | None = None
    ) -> Retrieval:
        n = CANDIDATES if self._reranker else limit
        if self._hybrid:
            found = await self._hybrid.search(
                query=query, embedding=embedding, limit=n, company=company
            )
        else:
            found = await self._chunks.search(embedding=embedding, limit=n, company=company)
        if not found:
            return Retrieval(chunks=[], relevant=False)

        if self._reranker:
            found = await rerank(self._reranker, query, found, limit)
            top = found[0]
            relevant = top.score >= RERANK_THRESHOLD
            if not relevant:  # реранкер не уверен: смотрим, есть ли слова запроса в куске
                cover = await self._chunks.query_coverage(
                    query=query, chunk_id=top.chunk_id, company=top.company
                )
                relevant = cover >= COVER_THRESHOLD
            return Retrieval(chunks=found, relevant=relevant)

        if self._hybrid:  # у гибрида score — RRF, косинус берём отдельным дешёвым запросом
            best = await self._chunks.search(embedding=embedding, limit=1, company=company)
            cosine = best[0].score if best else 0.0
        else:
            cosine = found[0].score
        return Retrieval(chunks=found, relevant=cosine >= COSINE_THRESHOLD)
