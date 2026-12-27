from contextlib import asynccontextmanager

from httpx import ASGITransport, AsyncClient

from app.api.deps import get_ask_service, get_current_company
from app.clients.embeddings import EmbeddingsError
from app.clients.llm import LLMBusyError
from app.main import app
from app.services.ask import NOT_FOUND_ANSWER, AskService
from tests.fakes import FakeChunks, FakeEmbeddings, FakeLLM


@asynccontextmanager
async def make_client(score, llm, embeddings=None):
    service = AskService(FakeChunks(score), embeddings or FakeEmbeddings(), llm)
    app.dependency_overrides[get_ask_service] = lambda: service  # подмена зависимости
    app.dependency_overrides[get_current_company] = lambda: "ACME"
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def event_names(text: str) -> list[str]:
    return [
        line.removeprefix("event: ") for line in text.splitlines() if line.startswith("event: ")
    ]


async def test_ask_returns_answer_with_sources():
    async with make_client(0.9, FakeLLM()) as client:
        response = await client.post("/ask", json={"question": "Q?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "answer [1]"
    assert body["sources"][0]["number"] == 1


async def test_ask_below_threshold_says_unknown():
    llm = FakeLLM()
    async with make_client(0.1, llm) as client:
        response = await client.post("/ask", json={"question": "Q?"})
    assert response.json() == {"answer": NOT_FOUND_ANSWER, "sources": []}
    assert llm.calls == 0


async def test_ask_busy_model_returns_503():
    async with make_client(0.9, FakeLLM(error=LLMBusyError("Model is busy"))) as client:
        response = await client.post("/ask", json={"question": "Q?"})
    assert response.status_code == 503


async def test_stream_event_order():
    async with make_client(0.9, FakeLLM()) as client:
        response = await client.post("/ask/stream", json={"question": "Q?"})
    assert response.status_code == 200
    assert event_names(response.text) == ["token", "token", "sources", "done"]


async def test_stream_busy_model_returns_503_before_stream():
    async with make_client(0.9, FakeLLM(error=LLMBusyError("Model is busy"))) as client:
        response = await client.post("/ask/stream", json={"question": "Q?"})
    assert response.status_code == 503


async def test_stream_error_midstream_sends_error_event():
    async with make_client(0.9, FakeLLM(fail_midstream=True)) as client:
        response = await client.post("/ask/stream", json={"question": "Q?"})
    assert response.status_code == 200  # код уже отправлен
    assert event_names(response.text) == ["token", "error"]


async def test_ask_embeddings_down_returns_503():
    embeddings = FakeEmbeddings(error=EmbeddingsError("Embeddings service unavailable"))
    async with make_client(0.9, FakeLLM(), embeddings) as client:
        response = await client.post("/ask", json={"question": "Q?"})
    assert response.status_code == 503


async def test_stream_embeddings_down_returns_503():
    embeddings = FakeEmbeddings(error=EmbeddingsError("Embeddings service unavailable"))
    async with make_client(0.9, FakeLLM(), embeddings) as client:
        response = await client.post("/ask/stream", json={"question": "Q?"})
    assert response.status_code == 503
