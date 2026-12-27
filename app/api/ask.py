from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.api.deps import get_ask_service, get_current_company
from app.api.sse import sse_event
from app.clients.embeddings import EmbeddingsError
from app.clients.llm import LLMError
from app.clients.reranker import RerankerError
from app.dto.ask import AskStream
from app.dto.chunk import FoundChunk
from app.schemas.ask import AskRequest, AskResponse, SourceOut
from app.services.ask import AskService

router = APIRouter(prefix="/ask", tags=["ask"])


@router.post("", response_model=AskResponse)
async def ask(
    body: AskRequest,
    service: AskService = Depends(get_ask_service),
    company: str = Depends(get_current_company),
) -> AskResponse:
    try:
        result = await service.ask(body.question, company)
    except (LLMError, EmbeddingsError, RerankerError) as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    return AskResponse(
        answer=result.answer,
        sources=[
            SourceOut(
                number=number,
                document_id=s.document_id,
                filename=s.filename,
                company=s.company,
                page=s.page,
                section=s.section,
                score=round(s.score, 3),
            )
            for number, s in enumerate(result.sources, start=1)
        ],
    )


def _sources_out(sources: list[FoundChunk]) -> list[dict[str, Any]]:
    return [
        SourceOut(
            number=n,
            document_id=s.document_id,
            filename=s.filename,
            company=s.company,
            page=s.page,
            section=s.section,
            score=round(s.score, 3),
        ).model_dump()
        for n, s in enumerate(sources, start=1)
    ]


async def _event_stream(stream: AskStream) -> AsyncIterator[str]:
    try:
        if stream.tokens is None:  # «не знаю»
            yield sse_event("token", {"text": stream.answer})
        else:
            async for text in stream.tokens:
                yield sse_event("token", {"text": text})
    except LLMError as exc:  # ошибка посреди потока
        yield sse_event("error", {"message": str(exc)})
        return
    yield sse_event("sources", {"sources": _sources_out(stream.sources)})  # последним
    yield sse_event("done", {})


@router.post("/stream")
async def ask_stream(
    body: AskRequest,
    service: AskService = Depends(get_ask_service),
    company: str = Depends(get_current_company),
) -> StreamingResponse:
    try:
        stream = await service.ask_stream(body.question, company)
    except (LLMError, EmbeddingsError, RerankerError) as exc:  # до потока → честный 503
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    return StreamingResponse(
        _event_stream(stream),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
