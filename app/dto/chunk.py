from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParsedBlock:
    """Результат парсера: кусок текста с привязкой к месту в документе."""

    text: str
    page: int | None = None  # для PDF
    section: str | None = None  # для DOCX и MD


@dataclass(frozen=True, slots=True)
class ChunkData:
    """Готовый кусок для записи в БД."""

    chunk_index: int
    text: str
    page: int | None
    section: str | None
    embedding: list[float]  # вектор из 1024 чисел


@dataclass(frozen=True, slots=True)
class FoundChunk:
    """Кусок, найденный по вопросу, с баллом сходства."""

    chunk_id: int
    document_id: int
    filename: str
    company: str
    page: int | None
    section: str | None
    text: str
    score: float
