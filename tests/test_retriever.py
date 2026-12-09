from typing import cast

from app.dto.chunk import FoundChunk
from app.repositories.chunk import ChunkRepository
from app.services.retriever import Retriever


def make_chunk(score: float) -> FoundChunk:
    return FoundChunk(
        chunk_id=1,
        document_id=1,
        filename="a.pdf",
        company="X",
        page=None,
        section=None,
        text="t",
        score=score,
    )


class FakeRepo:
    def __init__(self, score):
        self._score = score

    async def search(self, *, embedding, limit, company=None):
        return [make_chunk(self._score)]


class FakeReranker:
    def __init__(self, score):
        self._score = score

    async def rerank(self, query, documents):
        return [self._score] * len(documents)


def make_retriever(score: float, reranker: FakeReranker | None = None) -> Retriever:
    return Retriever(cast(ChunkRepository, FakeRepo(score)), reranker)


async def test_cosine_threshold_without_reranker():
    low = await make_retriever(0.4).search(query="q", embedding=[0.0], limit=3)
    high = await make_retriever(0.7).search(query="q", embedding=[0.0], limit=3)
    assert not low.relevant
    assert high.relevant


async def test_reranker_score_decides_when_enabled():
    # косинус высокий, но реранкер считает кусок нерелевантным
    no = await make_retriever(0.9, FakeReranker(-3.0)).search(query="q", embedding=[0.0], limit=3)
    yes = await make_retriever(0.3, FakeReranker(4.0)).search(query="q", embedding=[0.0], limit=3)
    assert not no.relevant
    assert yes.relevant
