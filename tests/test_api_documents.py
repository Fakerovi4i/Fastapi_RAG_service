from httpx import ASGITransport, AsyncClient

from app.main import app


async def test_unsupported_extension_returns_415():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/documents", files={"file": ("a.txt", b"hi")}, data={"company": "ACME"}
        )
    assert response.status_code == 415
