"""API keys: reader/admin enforced on the shared routes, constant-time compare, 401/403."""

import pytest
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient
from src import dependencies as deps
from src.auth import require_admin, require_reader
from src.config import AuthSettings, Settings
from src.main import app


def _set_keys(reader="reader-key", admin="admin-key"):
    settings = Settings(auth=AuthSettings(reader_key=reader, admin_key=admin))
    app.dependency_overrides[deps.get_settings] = lambda: settings


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.pop(deps.get_settings, None)


async def test_a_missing_or_wrong_key_is_refused(client):
    _set_keys()

    assert (await client.post("/api/v1/ask", json={"query": "latency"})).status_code == 401
    assert (
        await client.post("/api/v1/ask", json={"query": "latency"}, headers={"X-API-Key": "nope"})
    ).status_code == 401


async def test_the_reader_key_opens_read_routes(client):
    _set_keys()
    headers = {"X-API-Key": "reader-key"}

    assert (await client.post("/api/v1/ask", json={"query": "latency"}, headers=headers)).status_code == 200
    assert (await client.post("/api/v1/stream", json={"query": "latency"}, headers=headers)).status_code == 200
    assert (await client.get("/api/v1/knowledge/sources", headers=headers)).status_code == 200
    assert (
        await client.post("/api/v1/knowledge/hybrid-search", json={"query": "latency"}, headers=headers)
    ).status_code == 200


async def test_the_admin_key_also_works_as_a_reader_key(client):
    _set_keys()

    response = await client.post(
        "/api/v1/ask", json={"query": "latency"}, headers={"X-API-Key": "admin-key"}
    )

    assert response.status_code == 200


async def test_health_stays_open_for_probes(client):
    _set_keys()

    assert (await client.get("/api/v1/health")).status_code == 200


async def test_the_reader_key_is_refused_on_admin_actions():
    settings = Settings(auth=AuthSettings(reader_key="reader-key", admin_key="admin-key"))
    admin_app = FastAPI()
    admin_app.dependency_overrides[deps.get_settings] = lambda: settings

    @admin_app.post("/admin-only", dependencies=[Depends(require_admin)])
    async def admin_only():
        return {"ok": True}

    async with AsyncClient(transport=ASGITransport(app=admin_app), base_url="http://t") as c:
        assert (await c.post("/admin-only")).status_code == 401
        assert (await c.post("/admin-only", headers={"X-API-Key": "reader-key"})).status_code == 403
        assert (await c.post("/admin-only", headers={"X-API-Key": "admin-key"})).status_code == 200


async def test_with_no_keys_configured_the_api_is_open_for_development(client):
    app.dependency_overrides[deps.get_settings] = lambda: Settings(
        auth=AuthSettings(reader_key="", admin_key="")
    )

    assert (await client.post("/api/v1/ask", json={"query": "latency"})).status_code == 200
