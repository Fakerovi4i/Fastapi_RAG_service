from app.dto.chunk import FoundChunk
from app.services.ask import NOT_FOUND_ANSWER, AskService
from tests.fakes import FakeChunks, FakeEmbeddings, FakeLLM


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