from httpx import ASGITransport, AsyncClient

from app.api.deps import get_current_company
from app.main import app


async def test_unsupported_extension_returns_415():
    app.dependency_overrides[get_current_company] = lambda: "ACME"
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/documents", files={"file": ("a.txt", b"hi")})
    finally:
        app.dependency_overrides.pop(get_current_company, None)
    assert response.status_code == 415


async def test_upload_without_api_key_returns_401():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/documents", files={"file": ("a.pdf", b"hi")})
    assert response.status_code == 401
