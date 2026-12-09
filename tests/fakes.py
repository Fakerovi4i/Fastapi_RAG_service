from app.clients.llm import LLMUnavailableError
from app.dto.ask import Retrieval
from app.dto.chunk import FoundChunk


class FakeEmbeddings:
    def __init__(self, error: Exception | None = None):
        self._error = error

    async def embed(self, texts):
        if self._error:
            raise self._error
        return [[0.0] * 1024 for _ in texts]


class FakeChunks:
    def __init__(self, score: float | None):
        self._score = score

    async def search(self, *, query, embedding, limit, company=None):
        if self._score is None:
            return Retrieval(chunks=[], relevant=False)
        chunk = FoundChunk(
            document_id=1,
            filename="a.pdf",
            company="ACME",
            page=1,
            section=None,
            text="text",
            score=self._score,
            chunk_id=1,
        )
        return Retrieval(chunks=[chunk], relevant=self._score >= 0.55)


class FakeLLM:
    def __init__(self, error: Exception | None = None, fail_midstream: bool = False):
        self.calls = 0
        self._error = error  # ошибка ДО ответа (занята, недоступна)
        self._fail_midstream = fail_midstream  # обрыв посреди потока

    async def complete(self, messages):
        self.calls += 1
        if self._error:
            raise self._error
        return "answer [1]"

    async def stream(self, messages):
        self.calls += 1
        if self._error:
            raise self._error
        return self._tokens()  # как в настоящем клиенте: ошибки до потока

    async def _tokens(self):
        yield "hel"
        if self._fail_midstream:
            raise LLMUnavailableError("Model connection lost")
        yield "lo"
