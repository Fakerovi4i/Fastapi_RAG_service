import asyncio
import json
from collections.abc import AsyncIterator
from typing import Protocol

import httpx


class LLMError(Exception):
    """Базовая ошибка модели."""


class LLMBusyError(LLMError):
    """Модель занята другим запросом."""


class LLMUnavailableError(LLMError):
    """Модель недоступна: не отвечает, обрыв, таймаут, ошибка сервера."""


class LLMClient(Protocol):
    async def complete(self, messages: list[dict[str, str]]) -> str: ...
    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]: ...


# ошибки «обрыва»: соединение не установилось или порвалось
_RETRYABLE = (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError)
MAX_TOKENS = 512


class LlamaLLMClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 60.0,
        retries: int = 1,
        max_tokens: int = MAX_TOKENS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)
        self._lock = asyncio.Lock()  # один запрос в модель за раз
        self._retries = retries
        self._max_tokens = max_tokens

    async def complete(self, messages: list[dict[str, str]]) -> str:
        if self._lock.locked():  # кто-то уже генерирует → сразу отказ
            raise LLMBusyError("Model is busy")
        async with self._lock:
            return await self._request(messages)

    async def _request(self, messages: list[dict[str, str]]) -> str:
        payload = {"messages": messages, "temperature": 0.1, "max_tokens": self._max_tokens}
        for attempt in range(self._retries + 1):  # 1 попытка + 1 повтор
            try:
                response = await self._http.post("/v1/chat/completions", json=payload)
            except _RETRYABLE as exc:
                if attempt < self._retries:
                    continue  # обрыв → пробуем ещё раз
                raise LLMUnavailableError("Model connection failed") from exc
            except httpx.TimeoutException as exc:  # таймаут НЕ повторяем
                raise LLMUnavailableError("Model timed out") from exc

            if response.status_code >= 400:
                raise LLMUnavailableError(f"Model returned {response.status_code}")
            return response.json()["choices"][0]["message"]["content"]

        raise AssertionError("unreachable")  # для mypy: цикл всегда выходит раньше

    async def aclose(self) -> None:
        await self._http.aclose()

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        if self._lock.locked():
            raise LLMBusyError("Model is busy")
        await self._lock.acquire()  # берём замок вручную, отпустим в finally
        try:
            request = self._http.build_request(
                "POST",
                "/v1/chat/completions",
                json={
                    "messages": messages,
                    "temperature": 0.1,
                    "max_tokens": self._max_tokens,
                    "stream": True,
                },
            )
            response = await self._http.send(request, stream=True)  # получили заголовки
            if response.status_code >= 400:
                await response.aclose()
                raise LLMUnavailableError(f"Model returned {response.status_code}")
        except httpx.TimeoutException as exc:
            self._lock.release()
            raise LLMUnavailableError("Model timed out") from exc
        except httpx.HTTPError as exc:
            self._lock.release()
            raise LLMUnavailableError("Model connection failed") from exc
        except BaseException:
            self._lock.release()
            raise
        return self._iter_tokens(response)

    async def _iter_tokens(self, response: httpx.Response) -> AsyncIterator[str]:
        try:
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line.removeprefix("data: ")
                if data == "[DONE]":
                    return
                delta = json.loads(data)["choices"][0]["delta"]
                if text := delta.get("content"):
                    yield text
        except httpx.HTTPError as exc:  # обрыв посреди потока
            raise LLMUnavailableError("Model connection lost") from exc
        finally:
            await response.aclose()
            self._lock.release()  # замок освобождается всегда
