from collections import defaultdict
from dataclasses import replace

from app.dto.chunk import FoundChunk
from app.repositories.chunk import ChunkRepository

RRF_K = 60  # стандартная константа RRF
CANDIDATES = 30  # сколько кусков берём из каждого поиска


def rrf_merge(rankings: list[list[FoundChunk]], k: int = RRF_K) -> list[FoundChunk]:
    """Reciprocal Rank Fusion: балл куска = сумма 1 / (k + позиция) по спискам."""
    scores: dict[int, float] = defaultdict(float)
    by_id: dict[int, FoundChunk] = {}
    for ranking in rankings:
        for position, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] += 1 / (k + position)
            by_id.setdefault(chunk.chunk_id, chunk)
    ordered = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [replace(by_id[cid], score=scores[cid]) for cid in ordered]


class HybridSearch:
    def __init__(
        self, chunks: ChunkRepository, candidates: int = CANDIDATES, use_idf: bool = False
    ) -> None:
        self._chunks = chunks
        self._candidates = candidates
        self._use_idf = use_idf

    async def search(
        self, *, query: str, embedding: list[float], limit: int, company: str | None = None
    ) -> list[FoundChunk]:
        vector_hits = await self._chunks.search(
            embedding=embedding, limit=self._candidates, company=company
        )
        fulltext = (
            self._chunks.search_fulltext_idf if self._use_idf else self._chunks.search_fulltext
        )
        text_hits = await fulltext(query=query, limit=self._candidates, company=company)

        return rrf_merge([vector_hits, text_hits])[:limit]
