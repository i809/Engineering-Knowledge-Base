# Research: Engineering Knowledge Base

Decisions made for the remaining work. "Unverified" means not yet confirmed against the live service.

| Topic | Decision | Rationale | Alternatives |
|-------|----------|-----------|--------------|
| Airflow vs shared code | Install project deps in a separate virtualenv inside the Airflow image; DAG tasks run `python -m src.services.ingestion.cli` via BashOperator with `cwd=/opt/airflow` (src is mounted there) | Airflow 2.10.3's constraint file pins SQLAlchemy 1.4; our repository code uses 2.x APIs. The venv's minimal deps (sqlalchemy>=2, psycopg2, pgvector, pydantic-settings, httpx) were not yet install-tested | Upgrade to Airflow 3 (supports SQLAlchemy 2; larger change); separate worker container triggered by Airflow (more moving parts). Unverified until the image is built |
| Telegram process | Run the bot as its own compose service with a polling entry point, not inside the API | FIXES.md section 3: polling inside a multi-worker API duplicates updates | Webhook mode (needs public URL) |
| Owner restriction | Allow-list of one Telegram user ID in settings, checked before any handler | FIXES.md Phase 4 | Per-command checks (easy to miss one) |
| Reader/Admin keys | Two secrets in settings, constant-time compare, dependency applied to API and MCP routes | FIXES.md Phase 6; server-side enforcement | JWT (overkill for one owner) |
| MCP transport | Streamable HTTP with static bearer keys, served as its own process at `MCP__PUBLIC_URL` (default `http://127.0.0.1:8765/mcp`); reader and admin keys map to scopes, admin tools check the token | Keys must be enforced server-side, and stateful MCP sessions cannot run behind the API's 4 workers. Confirmed 2026-12-12 against MCP Python SDK 2.3.0 docs: `MCPServer` (renamed from `FastMCP`), `streamable_http_app()` mounted in Starlette with `session_manager.run()` in the host lifespan, `TokenVerifier`/`AuthSettings` for bearer auth, `get_access_token()` inside tools; SDK needs Python 3.11+ (repo is 3.12) | stdio only (no server-side key check); mounting in the multi-worker API |
| Rate limiting | Redis-backed limiter at the API/MCP layer | Redis already present; Section 8 requirement. Library choice to be confirmed in Phase 6/§8 | In-process limiter (breaks with multiple workers) |
| Server LLM | NVIDIA NIM via OpenAI-compatible endpoint, URL/model from settings | User decision; FIXES.md Phase 5 wants configurable endpoint | Gemini/Groq/OpenRouter (limits unchecked, not adopted) |
| Agent | LangGraph: scope check, split (max 4), search, retry weak once, answer; reranker score per chunk replaces all-or-nothing grading | FIXES.md Phase 5 and section 3 | Single-shot RAG |
| Cross-company balancing | Post-rerank step in `SearchService`: dedupe, min 2 per sub-question when relevant, max 3 per company (lifted when named), 12 total, never pad | FIXES.md section 5; values are tunable settings | Per-company retrieval (multiplies reranking cost) |
| Evaluation | pytest-based runner with code checks (recall@50, nDCG@8, citation validity, tool/source action); Ragas judge only for faithfulness/relevance | FIXES.md section 7 | LLM-judge-first (costly, noisy) |
| Observability | Langfuse spans per step; trace ID in agentic response; secrets scrubbed | FIXES.md section 7 | Plain logs |
| Crawl limits | Cap URLs per source (done: 200) and add depth/crawl-delay handling to discovery | FIXES.md Phase 3 "limit pages and depth" is only partly implemented | none |
| Provider terms | Check Exa and Parallel storage terms using TinyFish fetch before storing their content | FIXES.md Phase 3 and constitution VI | Assume permitted (rejected) |
| Diagrams | LlamaParse after 10-image test; fall back to a vision model if relationships are not explained | FIXES.md Phase 3 | Skip diagrams |

No NEEDS CLARIFICATION items remain; the unverified rows are scheduled as verification tasks, not assumed true.

## Provider storage terms (checked 2026-12-07 with TinyFish search/fetch; not legal advice)

| Provider | What the terms say | Source | Implication |
|----------|--------------------|--------|-------------|
| Parallel Extract | Customer Terms: customer shall not "copy, cache, or store any significant portion of any Customer Output to create the AI and Data Selling Services", and shall not "divert requests ... away from the Services (such as by making available Customer Outputs from previous queries for future uses ...)". Only snippets and clause (xi) were read in full; the definition of "AI and Data Selling Services" was not read | https://parallel.ai/customer-terms.md | Storing extracted pages in our own index to answer later queries is plausibly "making Customer Outputs from previous queries available for future uses". Treat as NOT permitted for stored content until Parallel confirms in writing |
| Exa | Terms of Service 4.2(a): you may not "download, modify, copy, distribute, ... reproduce, duplicate ... any information contained on, or obtained from or through, the Services, except for temporary files that are automatically cached by your web browser", unless permitted "in writing". This is the Exa Labs ToS PDF (undated); a separate API customer agreement may differ and was not found | https://exa.ai/assets/Exa_Labs_Terms_of_Service.pdf | Exa is used only to discover URLs and its page content is never stored, but URLs are still "information obtained through the Services". Lower risk than Parallel; get written confirmation before relying on it |
| TinyFish | Terms not checked in this pass | - | Check before first live use (it is the primary provider) |
| Crawl4AI | Cloud plan first (API key, free plan then paid), self-hosted container as fallback; site terms and robots.txt still apply | project licence | Clean for storage |
| LlamaParse | Terms not checked in this pass | - | Check before storing generated diagram descriptions |

