from app.worker.tasks import index_document


class IndexQueue:
    async def enqueue(self, document_id: int) -> None:
        await index_document.kiq(document_id)
