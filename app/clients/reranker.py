from typing import Protocol

import httpx


class RerankerError(Exception):
    """Сервис реранкера недоступен или ответил ошибкой."""


class RerankerClient(Protocol):
    async def rerank(self, query: str, documents: list[str]) -> list[float]: ...


class LlamaRerankerClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        """Баллы в том же порядке, что и documents."""
        if not documents:
            return []
        try:
            response = await self._http.post(
                "/v1/rerank", json={"query": query, "documents": documents}
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RerankerError("Reranker service unavailable") from exc
        scores = [0.0] * len(documents)
        for item in response.json()["results"]:
            scores[item["index"]] = item["relevance_score"]
        return scores

    async def aclose(self) -> None:
        await self._http.aclose()
