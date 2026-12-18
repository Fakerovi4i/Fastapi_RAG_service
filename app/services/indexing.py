import asyncio
import logging

from sqlalchemy.ext.asyncio import AsyncSession

from app.chunking.chunker import Chunker
from app.clients.embeddings import EmbeddingsClient
from app.dto.chunk import ChunkData
from app.parsing.registry import parse_file
from app.repositories.chunk import ChunkRepository
from app.repositories.document import DocumentRepository

logger = logging.getLogger(__name__)


class IndexingService:
    def __init__(
        self,
        session: AsyncSession,
        documents: DocumentRepository,
        chunks: ChunkRepository,
        chunker: Chunker,
        embeddings: EmbeddingsClient,
    ) -> None:
        self._session = session
        self._documents = documents
        self._chunks = chunks
        self._chunker = chunker
        self._embeddings = embeddings

    async def index(self, document_id: int) -> None:
        document = await self._documents.get(document_id)
        if document is None:
            logger.warning("Document %s not found", document_id)
            return
        if document.status == "done":
            return

        try:
            blocks = await asyncio.to_thread(parse_file, document.file_path)
            pieces = self._chunker.split(blocks)
            if not pieces:
                raise ValueError("No text extracted from document")

            vectors = await self._embeddings.embed([p.text for p in pieces])

            chunks = [
                ChunkData(chunk_index=i, text=p.text, page=p.page, section=p.section, embedding=v)
                for i, (p, v) in enumerate(zip(pieces, vectors, strict=True))
            ]
            await self._chunks.replace_for_document(
                document_id=document.id, company=document.company, chunks=chunks
            )
            document.status = "done"
            document.error = None
            await self._session.commit()  # куски + статус — одним коммитом
        except Exception as exc:
            await self._session.rollback()  # откатываем недописанные куски
            logger.exception("Indexing failed for document %s", document_id)
            document.status = "failed"
            document.error = str(exc)
            await self._session.commit()
