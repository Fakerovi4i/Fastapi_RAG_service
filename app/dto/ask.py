from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.dto.chunk import FoundChunk


@dataclass(frozen=True, slots=True)
class AskResult:
    answer: str
    sources: list[FoundChunk]


@dataclass(slots=True)
class AskStream:
    sources: list[FoundChunk]
    tokens: AsyncIterator[str] | None  # None — модель не вызывалась («не знаю»)
    answer: str | None = None  # готовый ответ для «не знаю»


@dataclass(frozen=True, slots=True)
class Retrieval:
    chunks: list[FoundChunk]
    relevant: bool  # False — «не знаю», модель не зовём
