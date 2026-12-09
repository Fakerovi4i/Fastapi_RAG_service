import httpx

from app.clients.reranker import LlamaRerankerClient
from app.dto.chunk import FoundChunk
from app.services.reranking import rerank


def chunk(chunk_id: int, text: str) -> FoundChunk:
    return FoundChunk(
        chunk_id=chunk_id,
        document_id=1,
        filename="a.pdf",
        company="X",
        page=None,
        section=None,
        text=text,
        score=0.0,
    )


class FakeReranker:
    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        return [float(len(d)) for d in documents]  # длиннее текст — выше балл


async def test_client_puts_scores_in_input_order():
    def handler(request: httpx.Request) -> httpx.Response:
        results = [{"index": 1, "relevance_score": -5.0}, {"index": 0, "relevance_score": 8.0}]
        return httpx.Response(200, json={"results": results})

    client = LlamaRerankerClient("http://test", transport=httpx.MockTransport(handler))
    assert await client.rerank("q", ["a", "b"]) == [8.0, -5.0]
    await client.aclose()


async def test_rerank_sorts_and_cuts_to_top_k():
    chunks = [chunk(1, "a"), chunk(2, "ccc"), chunk(3, "bb")]
    result = await rerank(FakeReranker(), "q", chunks, top_k=2)
    assert [c.chunk_id for c in result] == [2, 3]
