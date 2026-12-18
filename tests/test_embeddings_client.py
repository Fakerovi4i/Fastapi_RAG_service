import httpx
import pytest

from app.clients.embeddings import EmbeddingsError, LlamaEmbeddingsClient


def make_client(handler) -> LlamaEmbeddingsClient:
    return LlamaEmbeddingsClient("http://test", transport=httpx.MockTransport(handler))


async def test_connection_error_becomes_embeddings_error():
    def handler(request):
        raise httpx.ConnectError("boom", request=request)

    with pytest.raises(EmbeddingsError):
        await make_client(handler).embed(["a"])


async def test_server_error_becomes_embeddings_error():
    client = make_client(lambda request: httpx.Response(500))
    with pytest.raises(EmbeddingsError):
        await client.embed(["a"])
