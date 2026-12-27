import asyncio
import json
from typing import Any

import httpx
import pytest

from app.clients.llm import MAX_TOKENS, LlamaLLMClient, LLMBusyError, LLMUnavailableError

MESSAGES = [{"role": "user", "content": "hi"}]

SSE = (
    b'data: {"choices": [{"delta": {"content": "hel"}}]}\n\n'
    b'data: {"choices": [{"delta": {"content": "lo"}}]}\n\n'
    b"data: [DONE]\n\n"
)


def ok_response() -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})


def make_client(handler) -> LlamaLLMClient:
    return LlamaLLMClient("http://test", transport=httpx.MockTransport(handler))


async def test_second_request_gets_busy_while_first_is_running():
    started = asyncio.Event()
    release = asyncio.Event()

    async def handler(request):
        started.set()
        await release.wait()  # первый запрос «думает», пока мы его не отпустим
        return ok_response()

    client = make_client(handler)
    first = asyncio.create_task(client.complete(MESSAGES))
    await started.wait()  # первый уже внутри замка

    with pytest.raises(LLMBusyError):
        await asyncio.wait_for(client.complete(MESSAGES), timeout=1)

    release.set()
    assert await first == "answer"
    assert await client.complete(MESSAGES) == "answer"  # замок снова свободен


async def test_retries_once_on_connection_error():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("boom", request=request)
        return ok_response()

    assert await make_client(handler).complete(MESSAGES) == "answer"
    assert calls == 2


async def test_gives_up_after_repeated_connection_errors():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("boom", request=request)

    with pytest.raises(LLMUnavailableError):
        await make_client(handler).complete(MESSAGES)
    assert calls == 2  # первая попытка и один повтор


async def test_timeout_is_not_retried():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMUnavailableError):
        await make_client(handler).complete(MESSAGES)
    assert calls == 1


async def test_server_error_is_not_retried():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    with pytest.raises(LLMUnavailableError):
        await make_client(handler).complete(MESSAGES)
    assert calls == 1


async def test_request_contains_max_tokens():
    seen: dict[str, Any] = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return ok_response()

    await make_client(handler).complete(MESSAGES)
    assert seen["max_tokens"] == MAX_TOKENS


async def test_stream_yields_tokens_with_max_tokens_and_releases_lock():
    seen: dict[str, Any] = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, content=SSE)

    client = make_client(handler)
    tokens = [token async for token in await client.stream(MESSAGES)]

    assert tokens == ["hel", "lo"]
    assert seen["max_tokens"] == MAX_TOKENS
    assert seen["stream"] is True
    assert not client._lock.locked()  # замок освобождён после конца потока
