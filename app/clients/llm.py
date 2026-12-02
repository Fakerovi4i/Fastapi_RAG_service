import asyncio
from typing import Protocol

import httpx


class LLMError(Exception):
    """Базовая ошибка модели."""

class LLMBusyError(LLMError):
    """Модель занята другим запросом."""

class LLMUnavailableError(LLMError):
    """Модель недоступна: не отвечает, обрыв, таймаут, ошибка сервера."""


class LLMClient(Protocol):
    async def complete(self, messages: list[dict[str, str]]) -> str:
        ...


# ошибки «обрыва»: соединение не установилось или порвалось
_RETRYABLE = (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError)


class LlamaLLMClient:
    def __init__(self, base_url: str, timeout: float = 60.0, retries: int = 1) -> None:
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout)
        self._lock = asyncio.Lock() # один запрос в модель за раз
        self._retries = retries

    async def complete(self, messages: list[dict[str, str]]) -> str:
        if self._lock.locked(): # кто-то уже генерирует → сразу отказ
            raise LLMBusyError("Model is busy")
        async with self._lock:
            return await self._request(messages)

    async def _request(self, messages: list[dict[str, str]]) -> str:
        payload = {"messages": messages, "temperature": 0.1}
        for attempt in range(self._retries + 1): # 1 попытка + 1 повтор
            try:
                response = await self._http.post("/v1/chat/completions", json=payload)
            except _RETRYABLE as exc:
                if attempt < self._retries:
                    continue # обрыв → пробуем ещё раз
                raise LLMUnavailableError("Model connection failed") from exc
            except httpx.TimeoutException as exc: # таймаут НЕ повторяем
                raise LLMUnavailableError("Model timed out") from exc

            if response.status_code >= 400:
                raise LLMUnavailableError(f"Model returned {response.status_code}")
            return response.json()["choices"][0]["message"]["content"]

        raise AssertionError("unreachable") # для mypy: цикл всегда выходит раньше

    async def aclose(self) -> None:
        await self._http.aclose()