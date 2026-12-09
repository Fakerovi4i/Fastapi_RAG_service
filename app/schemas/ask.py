from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        return value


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
