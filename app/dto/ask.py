from dataclasses import dataclass

from app.dto.chunk import FoundChunk


@dataclass(frozen=True, slots=True)
class AskResult:
    answer: str
    sources: list[FoundChunk]