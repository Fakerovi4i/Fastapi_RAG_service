from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import get_ask_service
from app.clients.llm import LLMError
from app.schemas.ask import AskRequest, AskResponse, SourceOut
from app.services.ask import AskService

router = APIRouter(prefix="/ask", tags=["ask"])


@router.post("", response_model=AskResponse)
async def ask(
    body: AskRequest,
    service: AskService = Depends(get_ask_service),
) -> AskResponse:
    try:
        result = await service.ask(body.question, body.company)
    except LLMError as exc:                     # занята или недоступна → 503
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc))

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