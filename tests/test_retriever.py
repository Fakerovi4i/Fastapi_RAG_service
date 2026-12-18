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
    def __init__(self, score: float, cover: float = 0.0) -> None:
        self._score = score
        self._cover = cover

    async def search(self, *, embedding, limit, company=None):
        return [make_chunk(self._score)]

    async def query_coverage(self, *, query, chunk_id, company):
        return self._cover


class FakeReranker:
    def __init__(self, score):
        self._score = score

    async def rerank(self, query, documents):
        return [self._score] * len(documents)


def make_retriever(
    score: float, reranker: FakeReranker | None = None, cover: float = 0.0
) -> Retriever:
    return Retriever(cast(ChunkRepository, FakeRepo(score, cover)), reranker)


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


async def search(retriever: Retriever):
    return await retriever.search(query="q", embedding=[0.0], limit=3)


async def test_short_query_with_low_rerank_but_words_in_chunk_is_known():
    # «stylus eraser»: реранкер −4.4, но оба слова есть в куске
    assert (await search(make_retriever(0.5, FakeReranker(-4.4), cover=0.56))).relevant


async def test_offtopic_with_positive_rerank_but_no_words_is_unknown():
    # «capital of France»: реранкер 0.77, слов запроса в куске нет
    assert not (await search(make_retriever(0.4, FakeReranker(0.77), cover=0.0))).relevant


async def test_confident_reranker_is_enough_for_codes():
    assert (await search(make_retriever(0.3, FakeReranker(3.0), cover=0.1))).relevant


async def test_low_rerank_and_low_cover_is_unknown():
    assert not (await search(make_retriever(0.5, FakeReranker(-4.0), cover=0.3))).relevant
