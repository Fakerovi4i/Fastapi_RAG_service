from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status

from app.api.deps import get_document_service
from app.parsing.registry import PARSERS
from app.schemas.document import DocumentOut
from app.services.document import DocumentService, UnsupportedFileTypeError

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    response: Response,
    file: UploadFile = File(...),
    company: str = Form(..., max_length=100),
    service: DocumentService = Depends(get_document_service),
) -> DocumentOut:
    company = company.strip()
    if not company:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "company must not be empty")

    data = await file.read()
    try:
        document, created = await service.upload(
            company=company, filename=file.filename or "unnamed", data=data
        )
    except UnsupportedFileTypeError:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Supported: {', '.join(PARSERS)}",
        ) from None

    if not created:
        response.status_code = status.HTTP_200_OK
    return DocumentOut.model_validate(document)


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(
    document_id: int,
    service: DocumentService = Depends(get_document_service),
) -> DocumentOut:
    document = await service.get(document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return DocumentOut.model_validate(document)
