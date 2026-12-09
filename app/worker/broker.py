from taskiq import SimpleRetryMiddleware, TaskiqEvents, TaskiqState
from taskiq_redis import RedisStreamBroker

from app.clients.embeddings import LlamaEmbeddingsClient
from app.core.config import settings

broker = RedisStreamBroker(url=settings.redis_url).with_middlewares(
    SimpleRetryMiddleware(default_retry_count=3)
)


@broker.on_event(TaskiqEvents.WORKER_STARTUP)
async def on_startup(state: TaskiqState) -> None:
    state.embeddings = LlamaEmbeddingsClient(settings.embeddings_base_url)


@broker.on_event(TaskiqEvents.WORKER_SHUTDOWN)
async def on_shutdown(state: TaskiqState) -> None:
    await state.embeddings.aclose()
