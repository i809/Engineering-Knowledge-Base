"""MCP server: the five tools from `contracts/mcp-tools.md` on shared services.

A separate process from the API: Streamable HTTP sessions are stateful, the API
runs several workers, and two clients must see the same corpus. Reader keys get
search, document reads and source listing; admin keys also add and disable
sources. The server never calls an LLM.
"""

import logging
import secrets
import time
from contextlib import asynccontextmanager, nullcontext
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

import uvicorn
from mcp.server import MCPServer
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import AnyHttpUrl
from src.config import Settings, get_settings
from src.db.factory import make_database
from src.observability.logging import configure_logging
from src.observability.metrics import (
    CONTENT_TYPE_LATEST,
    MCP_TOOL_CALLS_TOTAL,
    MCP_TOOL_DURATION_SECONDS,
    render_metrics,
)
from src.repositories.knowledge import KnowledgeRepository
from src.services.embeddings.sentence_transformers.factory import make_models_client
from src.services.ingestion.factory import make_searchers
from src.services.ingestion.manager import SourceManager
from src.services.langfuse.client import LangfuseTracer
from src.services.search.factory import make_search_service
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount

logger = logging.getLogger(__name__)

READ_SCOPE = "read"
ADMIN_SCOPE = "admin"
MAX_SUB_QUESTIONS = 4
TOP_K_PER_SUB_QUESTION = 5


class StaticKeyVerifier(TokenVerifier):
    """Map the configured reader/admin keys to their scopes, in constant time."""

    def __init__(self, reader_key: str, admin_key: str, resource: str):
        self._reader_key = reader_key
        self._admin_key = admin_key
        self._resource = resource

    async def verify_token(self, token: str) -> Optional[AccessToken]:
        reader = bool(self._reader_key) and secrets.compare_digest(token, self._reader_key)
        admin = bool(self._admin_key) and secrets.compare_digest(token, self._admin_key)
        if reader:
            scopes = [READ_SCOPE]
        elif admin:
            scopes = [READ_SCOPE, ADMIN_SCOPE]
        else:
            return None
        return AccessToken(
            token=token,
            client_id="admin" if admin else "reader",
            scopes=scopes,
            resource=self._resource,
        )


def _require_admin() -> None:
    token = get_access_token()
    if token is None or ADMIN_SCOPE not in token.scopes:
        raise ToolError("Admin key required to change sources")


def _hit_dict(hit: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "title": hit.get("title", ""),
        "url": hit.get("content_url", ""),
        "source": hit.get("source_domain", ""),
        "heading": hit.get("heading"),
        "text": hit.get("chunk_text", ""),
        "rerank_score": hit.get("rerank_score"),
    }


def _run_tool(
    tracer: Optional[LangfuseTracer],
    tool: str,
    input_data: Dict[str, Any],
    metadata: Dict[str, Any],
    action: Callable[[], Any],
    summarise: Callable[[Any], Dict[str, Any]],
):
    """Run one MCP tool body with a scrubbed Langfuse span and bounded metrics."""
    started = time.perf_counter()
    span_cm = (
        tracer.start_span(
            name=f"mcp.{tool}",
            input_data=input_data,
            metadata={"tool": tool},
        )
        if tracer is not None
        else nullcontext(None)
    )
    with span_cm as span:
        try:
            result = action()
        except Exception as exc:
            elapsed = time.perf_counter() - started
            MCP_TOOL_CALLS_TOTAL.labels(tool=tool, status="error").inc()
            MCP_TOOL_DURATION_SECONDS.labels(tool=tool).observe(elapsed)
            if tracer is not None:
                error_name = type(exc).__name__
                tracer.update_span(
                    span,
                    output={"error": error_name},
                    metadata={"tool": tool, "latency_ms": round(elapsed * 1000, 1)},
                    level="ERROR",
                    status_message=error_name,
                )
            raise
        elapsed = time.perf_counter() - started
        MCP_TOOL_CALLS_TOTAL.labels(tool=tool, status="ok").inc()
        MCP_TOOL_DURATION_SECONDS.labels(tool=tool).observe(elapsed)
        if tracer is not None:
            tracer.update_span(
                span,
                output=summarise(result),
                metadata={
                    **metadata,
                    "tool": tool,
                    "latency_ms": round(elapsed * 1000, 1),
                },
            )
        return result


def _search_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    blocks = result.get("results", [])
    return {
        "result_count": len(blocks),
        "hit_counts": [len(block["hits"]) for block in blocks],
        "confidence": [block["confidence"] for block in blocks],
        "low_confidence": bool(result.get("low_confidence")),
        "degraded": bool(result.get("degraded")),
    }


def build_server(
    settings: Settings,
    search_service,
    repo: KnowledgeRepository,
    manager: SourceManager,
    tracer: Optional[LangfuseTracer] = None,
) -> MCPServer:
    """Register the tools on an empty server with static-key bearer auth."""
    if not settings.auth.reader_key and not settings.auth.admin_key:
        raise RuntimeError(
            "Set AUTH__READER_KEY and AUTH__ADMIN_KEY before running the MCP server"
        )

    resource = settings.mcp.public_url
    mcp = MCPServer(
        "engineering-knowledge-base",
        token_verifier=StaticKeyVerifier(
            settings.auth.reader_key, settings.auth.admin_key, resource
        ),
        auth=AuthSettings(
            issuer_url=AnyHttpUrl(resource),
            resource_server_url=AnyHttpUrl(resource),
            required_scopes=[READ_SCOPE],
            validate_token_resource=True,
        ),
    )

    @mcp.tool()
    def search_documents(
        queries: List[str], source: Optional[str] = None
    ) -> Dict[str, Any]:
        """Search the engineering knowledge base and return cited passages.

        Split a broad question into 1-4 focused sub-questions (one per tool,
        product, or concept) and pass them together. If a sub-question returns
        `low_confidence`, reword that sub-question once and search again.
        Pass `source` only to restrict results to one domain.
        """
        def run() -> Dict[str, Any]:
            cleaned = [q.strip() for q in queries if q and q.strip()]
            if not 1 <= len(cleaned) <= MAX_SUB_QUESTIONS:
                raise ToolError(f"Pass 1 to {MAX_SUB_QUESTIONS} non-empty sub-questions")

            result = search_service.search(
                cleaned, top_k=TOP_K_PER_SUB_QUESTION, source_domain=source
            )
            if len(result.groups) != len(cleaned):
                raise ToolError("Search did not return results for every sub-question")

            blocks = []
            for question, group in zip(cleaned, result.groups):
                hits = [
                    _hit_dict(hit) for hit in group.hits[:TOP_K_PER_SUB_QUESTION]
                ]
                blocks.append(
                    {
                        "query": question,
                        "confidence": group.confidence,
                        "degraded": group.degraded,
                        "hits": hits,
                    }
                )

            return {
                "low_confidence": any(block["confidence"] == "low" for block in blocks),
                "degraded": any(block["degraded"] for block in blocks),
                "results": blocks,
            }

        return _run_tool(
            tracer,
            "search_documents",
            {"queries": list(queries), "source": source},
            {"source": source} if source is not None else {},
            run,
            _search_summary,
        )

    @mcp.tool()
    def get_document(url: str) -> Dict[str, Any]:
        """Read the full stored text of one document by its exact URL."""

        def run() -> Dict[str, Any]:
            document = repo.get_document(url)
            if document is None:
                raise ToolError(f"No enabled document stored at {url}")
            text = "\n\n".join(
                f"{chunk['heading']}\n{chunk['text']}" if chunk.get("heading") else chunk["text"]
                for chunk in document["chunks"]
            )
            return {
                "url": document["url"],
                "title": document["title"],
                "source": document["source_domain"],
                "content_type": document["content_type"],
                "authors": document["authors"],
                "published_date": document["published_date"],
                "text": text,
            }

        return _run_tool(
            tracer,
            "get_document",
            {"url": url},
            {},
            run,
            lambda result: {
                "title": result.get("title", ""),
                "source": result.get("source", ""),
                "characters": len(result.get("text", "")),
            },
        )

    @mcp.tool()
    def list_sources() -> List[Dict[str, Any]]:
        """List every source with its domain, enabled state, document count and last run."""
        return _run_tool(
            tracer,
            "list_sources",
            {},
            {},
            repo.list_sources,
            lambda result: {"result_count": len(result)},
        )

    @mcp.tool()
    def add_source(url: str = "", name: str = "") -> Dict[str, Any]:
        """Add a source by URL (queues ingestion) or by company name (asks first).

        Admin only. A name is resolved to its site and returned as a confirmation
        request; call again with that site's URL to queue it.
        """

        def run() -> Dict[str, Any]:
            _require_admin()
            if bool(url) == bool(name):
                raise ToolError("Pass exactly one of url or name")
            if url:
                result = manager.add_by_url(url)
                return {"domain": result.domain, "queued": result.queued}
            domain = manager.resolve_name(name)
            return {
                "domain": domain,
                "requires_confirmation": True,
                "next_step": f"Call add_source with url='https://{domain}' to queue ingestion.",
            }

        return _run_tool(
            tracer,
            "add_source",
            {"url": url, "name": name},
            {},
            run,
            lambda result: {
                "domain": result.get("domain"),
                "queued": bool(result.get("queued", False)),
                "requires_confirmation": bool(result.get("requires_confirmation", False)),
            },
        )

    @mcp.tool()
    def disable_source(domain: str) -> Dict[str, Any]:
        """Disable a source by domain. Admin only; its documents stop appearing in results."""

        def run() -> Dict[str, Any]:
            _require_admin()
            if not repo.set_source_enabled(domain, False):
                raise ToolError(f"Unknown source: {domain}")
            return {"domain": domain, "disabled": True}

        return _run_tool(
            tracer,
            "disable_source",
            {"domain": domain},
            {},
            run,
            lambda result: {
                "domain": result.get("domain"),
                "disabled": bool(result.get("disabled", False)),
            },
        )

    return mcp


def transport_security(public_url: str) -> TransportSecuritySettings:
    """Allow the public URL's host (any port) plus loopback.

    Binding to 0.0.0.0 in a container disables the SDK's localhost default, so
    the allowlist is explicit here and derived from what clients actually use.
    """
    parsed = urlparse(public_url)
    hostname = parsed.hostname or "127.0.0.1"
    allowed = {parsed.netloc, hostname, f"{hostname}:*"}
    for local in ("localhost", "127.0.0.1", "[::1]"):
        allowed.update({local, f"{local}:*"})
    return TransportSecuritySettings(allowed_hosts=sorted(allowed))


def create_app(settings: Optional[Settings] = None) -> Starlette:
    """Wire the database, shared search and source manager, and mount the server."""
    settings = settings or get_settings()

    database = make_database()
    repo = KnowledgeRepository(database.get_session)
    models_client = make_models_client(settings)
    search_service = make_search_service(settings, repo, models_client)
    manager = SourceManager(repo, make_searchers(settings.ingestion))

    mcp_tracer = LangfuseTracer(settings)
    mcp = build_server(settings, search_service, repo, manager, tracer=mcp_tracer)

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> Response:
        return JSONResponse({"status": "ok"})

    @mcp.custom_route("/metrics", methods=["GET"])
    async def metrics(request: Request) -> Response:
        return Response(content=render_metrics(), media_type=CONTENT_TYPE_LATEST)

    mcp_app = mcp.streamable_http_app(
        transport_security=transport_security(settings.mcp.public_url)
    )

    @asynccontextmanager
    async def lifespan(app: Starlette):
        async with mcp.session_manager.run():
            yield
        mcp_tracer.shutdown()
        models_client.close()
        database.teardown()

    return Starlette(routes=[Mount("/", app=mcp_app)], lifespan=lifespan)


def main() -> None:
    configure_logging()
    settings = get_settings()
    app = create_app(settings)
    logger.info("MCP server listening on %s:%s at %s", settings.mcp.host, settings.mcp.port, settings.mcp.public_url)
    uvicorn.run(app, host=settings.mcp.host, port=settings.mcp.port)


if __name__ == "__main__":
    main()
