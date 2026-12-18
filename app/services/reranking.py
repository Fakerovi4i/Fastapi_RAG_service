from dataclasses import replace

from app.clients.reranker import RerankerClient
from app.dto.chunk import FoundChunk


async def rerank(
    client: RerankerClient, query: str, chunks: list[FoundChunk], top_k: int
) -> list[FoundChunk]:
    """Переупорядочивает кандидатов по баллу реранкера и оставляет top_k."""
    scores = await client.rerank(query, [c.text for c in chunks])
    ordered = sorted(zip(chunks, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return [replace(chunk, score=score) for chunk, score in ordered[:top_k]]
