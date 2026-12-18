from typing import Protocol

import httpx

BATCH_SIZE = 16


class EmbeddingsError(Exception):
    """Сервис эмбеддингов недоступен или ответил ошибкой."""


class EmbeddingsClient(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class LlamaEmbeddingsClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            try:
                response = await self._http.post("/v1/embeddings", json={"input": batch})
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise EmbeddingsError("Embeddings service unavailable") from exc
            data = response.json()["data"]
            data.sort(key=lambda item: item["index"])
            vectors.extend(item["embedding"] for item in data)
        return vectors

    async def aclose(self) -> None:
        await self._http.aclose()
