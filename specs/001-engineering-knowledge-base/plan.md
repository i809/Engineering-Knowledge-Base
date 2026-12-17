# Implementation Plan: Engineering Knowledge Base

**Branch**: `001-engineering-knowledge-base` (work stays on `main`) | **Date**: 2026-12-07 | **Spec**: [spec.md](spec.md)
**Input**: Feature specification from `specs/001-engineering-knowledge-base/spec.md`

## Summary

Turn the arXiv curator into a cross-company engineering knowledge base. Phases 1-3 (database and search, Modal models client, ingestion) are built and tested offline; this plan covers finishing Phase 3's integration and live gates, then Phases 4-6 (Telegram, agent, MCP), cross-company balancing, evaluation/observability and the pre-release checklist. Source of truth for intent: `FIXES.md`, `Architecture brief.pdf`.

## Technical Context

**Language/Version**: Python 3.12 (uv)
**Primary Dependencies**: FastAPI, SQLAlchemy 2 + Alembic, pgvector, httpx, pydantic-settings, LangGraph, python-telegram-bot (existing), Langfuse v3, Modal SDK (dev), MCP Python SDK (Phase 6, to confirm)
**Storage**: ParadeDB `0.27.1-pg18` (PostgreSQL + pgvector + pg_search), Redis (cache only)
**Testing**: pytest; integration tests start a throwaway ParadeDB container; fake local HTTP servers for providers; mutation checks per module
**Target Platform**: Linux, Docker Compose; Modal (A10G) for models
**Project Type**: web-service plus workers (API, ingestion worker/CLI, Airflow, Telegram bot, MCP server)
**Performance Goals**: cold Modal is waited for (budget 180 s, about 30 s in practice); degraded BM25 answers only when Modal is down; targets in spec SC-001..SC-010, to be tuned on the evaluation set
**Constraints**: Modal free credit about 30 GPU hours/month; provider free tiers (TinyFish 150 URLs/min, Exa $10/mo, Parallel $5/mo, LlamaParse 10,000 credits/mo); one Modal container
**Scale/Scope**: tens of companies, thousands of pages, single owner

## Constitution Check

| Principle | Status | Note |
|-----------|--------|------|
| I Shared services | PASS | `SearchService` and `SourceManager`/`JobWorker` used by API and CLI. Phase 4-6 must reuse them (gate on every new interface) |
| II ParadeDB + Alembic | PASS | Pinned image; migration 0001. Leftover OpenSearch references (Airflow arXiv DAG, `tests/integration/test_services.py`, README, notebooks, prompts) still violate "no second engine" until removed (T-tasks in Phase 1/3) |
| III Modal + NIM | PARTIAL | Client built and tested; service never deployed. NIM health shows "healthy" with no key (possible false positive) |
| IV Degradation | PASS (logic) | Search/ask/cache paths tested; Modal-down ingestion deferral tested; live behaviour unverified |
| V Safe ingestion | PASS | Public-address check on every hop incl. images, robots.txt, domain approval; one-job-per-source index. robots.txt is fetched but crawl-delay/depth limits beyond the URL cap are not implemented |
| VI Provider chains | PARTIAL | Chains built against fake servers only; real endpoints/fields from docs; Exa/Parallel storage terms unchecked; LlamaParse endpoints unverified; 10-image test not run |
| VII Test-first | PARTIAL | Seams confirmed per phase and mutation checks run. Deviation: several Phase 3 modules (search providers, resolver, factory, LlamaParse adapter) had tests and code written in the same step, not red-first; mutation checks were used to compensate |

Gate result: no unjustified violation; the PARTIAL items are scheduled as gated tasks, not accepted as done.

## Project Structure

### Documentation (this feature)

```text
specs/001-engineering-knowledge-base/
├── plan.md  research.md  data-model.md  quickstart.md
├── contracts/   (api.md, mcp-tools.md, telegram-commands.md)
└── tasks.md     (/speckit-tasks)
```

### Source Code (repository root, as built plus planned)

```text
src/
├── config.py  main.py  dependencies.py
├── models/knowledge.py            # Source, Document, Chunk, Job
├── repositories/knowledge.py      # sources, documents, search, jobs
├── routers/                       # ask, knowledge, ping; (P5) agentic_ask; (P6) auth deps
├── services/
│   ├── search/                    # SearchService (hybrid, degrade, rerank)
│   ├── modal_models/ embeddings/ reranker/
│   ├── nvidia_nim/                # server LLM client
│   ├── ingestion/                 # chunker, safety, service, fetch chain, adapters,
│   │                              # discovery, resolver, jobs, manager, factory, cli
│   ├── agents/                    # (P5) LangGraph
│   ├── telegram/                  # (P4) separate service entry point
│   ├── mcp/                       # (P6) new
│   ├── evaluation/                # (P7) new
│   └── langfuse/ cache/
modal_app/                         # Modal service + benchmark
alembic/versions/
airflow/dags/knowledge_ingestion*  # thin DAG calling the CLI
tests/{unit,integration,api,eval}
```

**Structure Decision**: single Python repo; one package per concern under `src/services`; workers (ingestion, Telegram, MCP) are separate processes sharing that package.

## Phases and gates

| Phase | Remaining work | Gate (must pass before next) |
|-------|----------------|------------------------------|
| 1 | Remove OpenSearch leftovers; settle NIM health false positive | App starts; `rg -i opensearch src tests airflow` clean outside archived notebooks |
| 2 | Deploy Modal (user), run benchmark | GPU memory fits; cold start, latency, cost per 1,000 chunks recorded in FIXES.md |
| 3 | Airflow isolated venv + DAG test; live provider keys check; LlamaParse 10-image test; Exa/Parallel storage terms; remove arXiv/PDF code; crawl limits | Cerebras by URL then DeepMind by name, run twice live, no duplicates; DAG parses and runs in image |
| 4 | Bot as own service; owner-only guard; commands; confirmations; background jobs | list/add/remove/re-enable work; other account refused |
| 5 | Section-3 agent fixes; configurable endpoint; LangGraph scope/split/search/retry/answer; remove Ollama; rewrite 28 failing tests | Citations correct; out-of-scope and no-result behave |
| 6 | MCP server, Reader/Admin keys, shared search, API auth | Same question works from both tools with citations; reader write refused |
| §5 | Balancing step after rerank | Broad question spans companies without naming any |
| §7 | Evaluation set and runner, tracing coverage, feedback | Offline run reports code-based checks |
| §8 | Auth, rate limits, passwords, ports, cache versioning, trace ID, backup/restore, full cycle | Checklist all green |

## Complexity Tracking

| Item | Why needed | Simpler alternative rejected because |
|------|------------|--------------------------------------|
| Isolated virtualenv for Airflow tasks | Airflow 2.10.3 constraints pin SQLAlchemy 1.4; our code needs 2.x | Upgrading Airflow to 3.x is larger and untestable here; separate worker container duplicates scheduling |
| Three fetch providers + two search providers | Required by FIXES.md and constitution VI | Single provider fails on quota/blocks |
| Fake-server tests for providers | No live keys available during build | Live-only tests are flaky, cost credits, and cannot run in CI |

## Phase 10: Verified optimisations and evaluation reliability (2026-12-16)

Owner decisions: drop optimisation #4 (attention/kernel tuning); benchmark #5 before changing the
rerank profile and apply a lower cap only when quality does not drop; use Langfuse Cloud as the
only observability/dashboard/evaluation surface (no custom admin panel, no Opik, no dual
instrumentation). #7 is an exact-match query-embedding cache only: semantic caching is deferred
because it still needs a query embedding (cold Modal start remains), Redis here has no vector
index, and false hits would bypass the reranker.

### Evaluation reliability fixes (P0, no weakened seed expectations)

| Gap | Verified cause | Change | Proof |
|-----|----------------|--------|-------|
| R009 | `/ask`, `/stream`, Telegram free text and the eval `ask` handler never treat non-degraded low-confidence results as no-answer | Shared `is_low_confidence_no_answer` rule; return no-answer with no sources and no LLM call. Degraded BM25 behaviour stays unchanged | API, Telegram and eval-handler tests; live R009 |
| C005 | A company-name match can lift loose chunks above the rerank threshold; any graded hit produced a grounded answer | Explicit `NO_ANSWER` sentinel in `GENERATE_ANSWER_PROMPT`; the answer node maps it to `NO_GOOD_SOURCE` with no sources; prompt version bumped | Node test; live C005 |
| C006 | Sports questions can score at or above the guardrail threshold | Guardrail prompt lists sports/trivia and other out-of-scope categories explicitly; prompt version bumped; failure-open behaviour kept | Prompt/node tests; repeated live C006 |
| C003 | The splitter sometimes returns one query, so balancing never spans companies | Split prompt always splits comparisons, trade-offs, "both X and Y" and "which approach" questions into facet sub-questions; prompt version bumped | Split tests; repeated live C003 |
| R014 | `NVIDIA_NIM__TIMEOUT_SECONDS` default 120 s; the passing run needed 107 s at 300 s | Default 300 s in config and `.env.example` | Config test; live R014 |

### Optimisations (eval-gated)

1. **#7 exact-match query-embedding cache** (`src/services/cache/query_embeddings.py`): Redis key
   from embedding model + query-prompt version + exact query text; TTL from `REDIS__TTL_HOURS`;
   never cache failures; Redis errors are cache misses. Corpus version is not part of the key
   because a query vector is corpus-independent. Wired into the API, MCP, Telegram and evaluation
   through `EmbeddingsClientWrapper`.
2. **#1 batch sub-question work**: one `/embed` call for all sub-question queries, and one
   `/rerank` request carrying query-document groups. The Modal endpoint stays backward compatible
   for the existing single-query shape; the batch response is one score list per group in request
   order. `SearchService` keeps balance, confidence, degradation and cost accounting unchanged.
3. **#5 rerank profile**: keep the deployed default `RERANK_MAX_LENGTH=1024`. The request may
   carry a lower benchmark-only cap (`RERANKER__MAX_LENGTH`, bounded by the service default), so
   the live A/B can compare latency, ranking overlap and evaluation metrics without a code edit.
   Adopt a lower default only if the live evaluation shows no quality loss.
4. **#2 memory snapshots**: benchmark CPU snapshot cold start against the current ~30 s before
   enabling anything; GPU snapshots are alpha. Owner-confirmed live Modal run.
5. **#3 dynamic batching**: only if the existing concurrent stress check shows real request
   bursts; single-owner traffic is expected to stay sequential. No code change until measured.

### Gates

- Offline: focused tests, full `uv run pytest`, `uv run ruff check --fix`, `uv run mypy src/`.
- Owner-confirmed live: deploy the updated Modal service, run R009/C003/C005/C006/R014 repeatedly,
  then the #1 warm-latency and #5 rerank-length comparisons; record evidence in `FIXES.md` and
  always `make modal-down`.
- Release: T054, full live evaluation, provider-terms decision, secrets check; Langfuse Cloud is
  the only dashboard.
