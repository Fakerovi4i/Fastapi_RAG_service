import logging

from app.worker.broker import broker

logger = logging.getLogger(__name__)


@broker.task
async def index_document(document_id: int) -> None:
    logger.warning("index_document called for %s", document_id)