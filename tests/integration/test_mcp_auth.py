"""A reader key cannot call the admin tools over the real HTTP transport.

Fakes stand in for Postgres and Modal; the bearer auth, tool dispatch and error
mapping are the production ones. ASGI transport keeps the test off the network.
"""

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.transport_security import TransportSecuritySettings
from src.config import AuthSettings, MCPSettings, Settings
from src.services.ingestion.manager import AddResult
from src.services.mcp.server import build_server
from src.services.search.service import SearchResult
from starlette.applications import Starlette
from starlette.routing import Mount

RESOURCE = "http://127.0.0.1/mcp"


class FakeSearchService:
    def search(self, queries, top_k=10, source_domain=None):
        return SearchResult(hits=[], degraded=False, confidence="ok")


class FakeRepo:
    def __init__(self):
        self.disabled = []

    def list_sources(self):
        return [{"name": "Example", "domain": "example.com", "enabled": True}]

    def get_document(self, url):
        return None

    def set_source_enabled(self, domain, enabled):
        if domain != "example.com":
            return False
        self.disabled.append((domain, enabled))
        return True


class FakeManager:
    def __init__(self):
        self.added = []

    def add_by_url(self, url):
        self.added.append(url)
        return AddResult(domain="example.com", queued=True)

    def resolve_name(self, name):
        return "example.com"


def make_app(repo, manager):
    settings = Settings(
        auth=AuthSettings(reader_key="reader-key", admin_key="admin-key"),
        mcp=MCPSettings(public_url=RESOURCE),
    )
    server = build_server(settings, FakeSearchService(), repo, manager)
    security = TransportSecuritySettings(allowed_hosts=["127.0.0.1"])
    return server, Starlette(routes=[Mount("/", app=server.streamable_http_app(transport_security=security))])


async def call_key(key, app, tool, arguments):
    headers = {"Authorization": f"Bearer {key}"}
    timeout = httpx2.Timeout(30.0, read=300.0)
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app),
        base_url="http://127.0.0.1",
        headers=headers,
        timeout=timeout,
    ) as http_client:
        transport = streamable_http_client(RESOURCE, http_client=http_client)
        async with Client(transport) as client:
            return await client.call_tool(tool, arguments)


async def test_reader_key_cannot_add_or_disable_sources():
    repo, manager = FakeRepo(), FakeManager()
    server, app = make_app(repo, manager)

    async with server.session_manager.run():
        reader_add = await call_key("reader-key", app, "add_source", {"url": "https://example.com/new"})
        reader_disable = await call_key("reader-key", app, "disable_source", {"domain": "example.com"})
        reader_list = await call_key("reader-key", app, "list_sources", {})
        admin_disable = await call_key("admin-key", app, "disable_source", {"domain": "example.com"})

    assert reader_add.is_error
    assert reader_disable.is_error
    assert "Admin key required" in str(reader_disable.content)
    assert not reader_list.is_error
    assert not admin_disable.is_error
    assert repo.disabled == [("example.com", False)]
    assert manager.added == []
