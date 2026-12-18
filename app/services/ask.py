from typing import Protocol

from app.clients.embeddings import EmbeddingsClient
from app.clients.llm import LLMClient
from app.dto.ask import AskResult, AskStream, Retrieval
from app.dto.chunk import FoundChunk

TOP_K = 3
NOT_FOUND_ANSWER = "Не знаю: в документах этого нет"

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered sources below. "
    "After each fact put the source number in square brackets, e.g. [1] or [2]. "
    "If the sources do not contain the answer, say that you don't know. "
    "Answer briefly, in the language of the question."
)


def _source_label(chunk: FoundChunk) -> str:
    place = f"p. {chunk.page}" if chunk.page is not None else chunk.section
    return f"{chunk.filename}, {place}, {chunk.company}"


def build_messages(question: str, chunks: list[FoundChunk]) -> list[dict[str, str]]:
    context = "\n\n".join(
        f"[{number}] ({_source_label(chunk)})\n{chunk.text}"
        for number, chunk in enumerate(chunks, start=1)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n\n{context}\n\nQuestion: {question}"},
    ]


class ChunkSearch(Protocol):
    """Всё, что умеет искать куски по вектору."""

    async def search(
        self, *, query: str, embedding: list[float], limit: int, company: str | None = None
    ) -> Retrieval: ...


class AskService:
    def __init__(
        self,
        chunks: ChunkSearch,
        embeddings: EmbeddingsClient,
        llm: LLMClient,
        top_k: int = TOP_K,
    ) -> None:
        self._chunks = chunks
        self._embeddings = embeddings
        self._llm = llm
        self._top_k = top_k

    async def ask(self, question: str, company: str | None = None) -> AskResult:
        [vector] = await self._embeddings.embed([question])
        retrieval = await self._chunks.search(
            query=question, embedding=vector, limit=self._top_k, company=company
        )
        if not retrieval.relevant:
            return AskResult(answer=NOT_FOUND_ANSWER, sources=[])  # в ask_stream: AskStream(...)
        found = retrieval.chunks

        answer = await self._llm.complete(build_messages(question, found))
        return AskResult(answer=answer, sources=found)

    async def ask_stream(self, question: str, company: str | None = None) -> AskStream:
        [vector] = await self._embeddings.embed([question])
        retrieval = await self._chunks.search(
            query=question, embedding=vector, limit=self._top_k, company=company
        )
        if not retrieval.relevant:
            return AskStream(sources=[], tokens=None, answer=NOT_FOUND_ANSWER)
        found = retrieval.chunks

        tokens = await self._llm.stream(build_messages(question, found))  # ошибки 503 вылетят тут
        return AskStream(sources=found, tokens=tokens)
