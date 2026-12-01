from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParsedBlock:
    """Результат парсера: кусок текста с привязкой к месту в документе."""
    text: str
    page: int | None = None      # для PDF
    section: str | None = None   # для DOCX и MD