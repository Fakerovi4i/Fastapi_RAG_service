from app.dto.chunk import FoundChunk
from app.services.ask import NOT_FOUND_ANSWER, AskService


class FakeEmbeddings:
    async def embed(self, texts):
        return [[0.0] * 1024 for _ in texts]


class FakeLLM:
    def __init__(self):
        self.calls = 0

    async def complete(self, messages):
        self.calls += 1
        return "answer [1]"


class FakeChunks:
    def __init__(self, score: float | None):
        self._score = score

    async def search(self, *, embedding, limit, company=None):
        if self._score is None:
            return []
        return [FoundChunk(document_id=1, filename="a.pdf", company="ACME",
                           page=1, section=None, text="text", score=self._score)]


async def test_below_threshold_model_not_called():
    llm = FakeLLM()
    service = AskService(FakeChunks(0.1), FakeEmbeddings(), llm, threshold=0.5)
    result = await service.ask("question")
    assert result.answer == NOT_FOUND_ANSWER
    assert result.sources == []
    assert llm.calls == 0                                 # главное: модель не вызвана


async def test_above_threshold_returns_answer_with_sources():
    llm = FakeLLM()
    service = AskService(FakeChunks(0.9), FakeEmbeddings(), llm, threshold=0.5)
    result = await service.ask("question")
    assert result.answer == "answer [1]"
    assert len(result.sources) == 1
    assert llm.calls == 1