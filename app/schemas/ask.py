from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    company: str | None = Field(default=None, max_length=100)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        return value

    @field_validator("company")
    @classmethod
    def strip_company(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None


class SourceOut(BaseModel):
    number: int  # номер для ссылки в ответе
    document_id: int
    filename: str
    company: str
    page: int | None
    section: str | None
    score: float  # сходство с вопросом: ближе к 1 — похожее


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
