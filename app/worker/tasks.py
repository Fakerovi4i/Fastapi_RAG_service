from taskiq import Context, TaskiqDepends

from app.chunking.chunker import Chunker
from app.db.session import session_factory
from app.repositories.chunk import ChunkRepository
from app.repositories.document import DocumentRepository
from app.services.indexing import IndexingService
from app.worker.broker import broker


@broker.task(retry_on_error=True)
async def index_document(document_id: int, context: Context = TaskiqDepends()) -> None:
    async with session_factory() as session:  # своя сессия на каждую задачу
        service = IndexingService(
            session=session,
            documents=DocumentRepository(session),
            chunks=ChunkRepository(session),
            chunker=Chunker(),
            embeddings=context.state.embeddings,  # клиент из state
        )
        await service.index(document_id)
