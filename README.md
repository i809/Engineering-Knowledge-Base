# Engineering Knowledge Base

A cross-company engineering knowledge base. It ingests engineering blogs and docs from
company domains, indexes them in PostgreSQL (ParadeDB: pgvector + BM25), and answers
engineering questions with citations built from stored URLs. Retrieval is balanced across
companies when a broad question spans several of them, and the same services back the REST
API, the Telegram bot, the LangGraph agent and the MCP server.

## Architecture

| Piece | What it does |
|-------|--------------|
| **ParadeDB** (`paradedb/paradedb:0.27.1-pg18`) | The only store: pgvector vectors, pg_search BM25, RRF fusion, then rerank. Schema is managed by Alembic; the app never creates tables at startup. |
| **Modal** (`modal_app/models_service.py`) | Qwen3-Embedding-4B (1024-dim) and Qwen3-Reranker-4B on one A10G. Billed per second; `min_containers=0`, `max_containers=1`, 180 s scale-down. |
| **NVIDIA NIM** | Server LLM over an OpenAI-compatible endpoint (`NVIDIA_NIM__*`). Used by `/ask`, the agentic graph and the Ragas judge; never by MCP. |
| **Redis** | Exact-match answer and query-embedding caches plus the fixed-window rate limiter (`RateLimitMiddleware`); cache errors are misses. |
| **Langfuse Cloud** | Traces for search, rerank, LLM, tool and ingestion steps with tokens, latency, model/prompt versions and Modal cost; secrets are scrubbed. |
| **API** (`src/main.py`) | FastAPI, 4 uvicorn workers, router in `src/routers/`. |
| **MCP server** (`src/services/mcp/server.py`) | Streamable HTTP on its own port; reader and admin bearer keys. |
| **Telegram bot** (`src/services/telegram/`) | Owner-guarded bot plus ingestion worker in its own container. |
| **Airflow** (`airflow/dags/knowledge_ingestion_dag.py`) | Daily refresh of enabled sources. Airflow 2.10.3 keeps its metadata in its own `airflow_db` database; its entrypoint creates/updates the configured admin and deletes any legacy `admin` user. |

Invariants:

- One `SearchService` (`src/services/search/service.py`) and one `SourceManager`
  (`src/services/ingestion/manager.py`) sit behind every interface; routers and bots never
  re-implement retrieval or ingestion.
- Disabled sources never appear in results.
- Ingestion checks public addresses on every hop, honors robots.txt, restricts to approved
  domains, and treats page text as data, never instructions.
- When Modal is unreachable, stopped or over budget, search degrades to BM25-only and is
  marked `degraded`; degraded results are never cached or confidence-scored. Reranker
  failure alone returns RRF order marked `degraded`. Degraded BM25 results are still answered
  with the keyword-only notice.
- A non-degraded hybrid search whose best rerank score is below the low-confidence threshold
  returns a no-reliable-answer response with no LLM call and no citations.
- Query embeddings are cached in Redis only for an exact query, embedding model and
  query-prompt version; failed embedding calls and Redis errors are never cached and become
  misses.
- Agentic requests have a 300 s end-to-end deadline (`AGENTIC__TIMEOUT_SECONDS`). When it
  expires, remaining LLM/search/rewrite work is skipped and the response returns sources only
  with `degraded` and `answer_generation_failed` set (the internal trace records
  `budget_exhausted`); evaluation treats answer-generation failures as non-passing.
- Modal calls go through a per-process admission limit (`MODAL__MAX_CONCURRENT_REQUESTS=2`,
  `MODAL__QUEUE_TIMEOUT_SECONDS=5`). If no slot frees up in time, only that search fails fast
  to its degraded BM25 result without starting the 30 s Modal cooldown; dynamic batching is
  not enabled.

## Quick start

Prerequisites: Docker with Compose, Python 3.12, [uv](https://docs.astral.sh/uv/), a Modal
account, an NVIDIA NIM API key, and optionally Telegram and Langfuse credentials.

```bash
cp .env.example .env          # fill in the keys; at minimum set POSTGRES_PASSWORD
uv sync

docker compose up --build -d

# First run only: apply the schema (the app does not create tables at startup)
docker compose run --rm -v "$PWD:/work" -w /work api alembic upgrade head

# Deploy Modal when you need embeddings/reranking; stop it when done
make modal-up
make modal-status             # Tasks 0 means nothing is billing
make modal-down

curl http://localhost:8000/api/v1/health
```

`.env` holds the secrets. `POSTGRES_PASSWORD` is the one database password: `compose.yml`
derives every service's `POSTGRES_DATABASE_URL` and Airflow's connection from it. Set
`AUTH__READER_KEY` and `AUTH__ADMIN_KEY` before exposing the API or MCP server; with both
empty the API is open for local development.

## Services and ports

| Service | Published on host | Notes |
|---------|-------------------|-------|
| `api` | `8000` | REST API, 4 workers |
| `mcp` | `8765` | MCP server at `http://127.0.0.1:8765/mcp` |
| `airflow` | `127.0.0.1:8080` | Web UI, own `airflow_db` metadata database; requires non-default `AIRFLOW_ADMIN_USERNAME`/`AIRFLOW_ADMIN_PASSWORD` |
| `postgres` | internal only | `rag_db` (app) + `airflow_db`; no host port |
| `redis` | internal only | cache/rate limit; no host port |
| `telegram` | none | bot and ingestion worker; exits 0 and stays stopped when `TELEGRAM__ENABLED=false` |

Because PostgreSQL and Redis are not published, scripts that need them run inside the compose
network against the working tree:

```bash
docker compose run --rm -v "$PWD:/work" -w /work api python -m src.services.evaluation.cli
docker compose run --rm -v "$PWD:/work" -w /work api alembic upgrade head
```

The image ships `src/` only, so the bind mount is what gives the container `tests/`, `alembic.ini`
and a place to write reports.

## Auth and interfaces

- **REST API** (`X-API-Key` header): reader key for search, sources, `/ask`, `/stream`,
  `/ask-agentic`, `/feedback`; admin key for writes.
  - `GET /api/v1/health`
  - `POST /api/v1/knowledge/hybrid-search`
  - `GET /api/v1/knowledge/sources`, `GET /api/v1/knowledge/sources/{source_domain}`
  - `POST /api/v1/ask` — plain RAG answer; `POST /api/v1/stream` — streamed variant
  - `POST /api/v1/ask-agentic` — scope check, sub-question split, search, grade, retry,
    answer grouped by company with trade-offs and labelled suggestions
  - `POST /api/v1/feedback` — stores score, comment, question, answer, sources and trace ID
    in PostgreSQL; the Langfuse score is best effort
- **MCP** (`Authorization: Bearer <key>`), five tools on shared services and no server LLM:
  `search_documents` (1-4 sub-questions, optional `source`), `get_document`, `list_sources`
  for readers; `add_source`, `disable_source` for admin keys. MCP batches sub-questions
  through one shared `SearchService.search` call and traces each tool as an `mcp.<tool>`
  Langfuse span with scrubbed inputs.
- **Request correlation and logs**: every HTTP response (including streaming SSE) carries
  `X-Request-ID`; unsafe client values are replaced, and logs are structured JSON with the
  request ID and the same secret scrubbing used for traces.
- **Metrics**: `GET /metrics` on the API and MCP server is unauthenticated and rate-limit
  exempt for Prometheus scraping. Labels stay bounded (route templates, fixed outcomes) and
  never contain query text, URLs, API keys or user identifiers. Metrics include agentic
  request/per-node durations and deadline expirations, plus Modal in-flight requests,
  queue-wait times and backpressure rejections. See
  [Evaluation and observability](#evaluation-and-observability) and `FIXES.md` section 7 for
  the metric names and alert guidance.
- **Telegram** (owner only, `TELEGRAM__OWNER_USER_ID`): `/start`, `/help`, `/sources`, `/add`,
  `/remove`, `/enable`, `/delete`, `/jobs`; free text asks the agentic graph and answers carry
  👍/👎 buttons that store feedback with the trace ID.

## Ingestion

Sources are added by URL or by company name (name add proposes the official site and indexes
only after confirmation). The Airflow DAG refreshes enabled sources daily: only new or changed
pages are re-indexed, unchanged content hashes are skipped, and one failing page or source does
not stop the rest.

## Evaluation and observability

- Seed tasks: `tests/eval/tasks.yaml`, split into `regression` (must always pass) and
  `capability` sets. Each task names its interface (`search`, `ask`, `agentic_ask`, `mcp_*`,
  `source_*`) and its expectations (companies, caps, answer kind, citations, tools, actions).
- Code-based runner (`src/services/evaluation/runner.py`): recall@50, nDCG@8, company spread
  and caps, citation validity, tool/source actions; tasks whose corpus requirement is unmet or
  that mutate sources without `--allow-mutations` are skipped, never counted as passed.
- Live harness (`src/services/evaluation/cli.py`) observes tasks against real services:

  ```bash
  docker compose run --rm -v "$PWD:/work" -w /work api python -m src.services.evaluation.cli
  docker compose run --rm -v "$PWD:/work" -w /work api python -m src.services.evaluation.cli \
      --id R008 --judge --report tests/eval/last-run.json
  ```

  Flags: `--set regression|capability`, `--limit`, `--top-k`, `--id` (repeatable), `--judge`
  (Ragas faithfulness/answer relevancy), `--allow-mutations` (only with no ingestion worker
  running), `--tasks`, `--report`, `--no-report`. A live run calls paid Modal and NIM
  services; confirm before running and `make modal-down` afterwards.
- Failed answers become eval candidates. Without `--append` the command prints them as YAML;
  writing into `tests/eval/tasks.yaml` is opt-in:

  ```bash
  docker compose run --rm -v "$PWD:/work" -w /work api python -m src.services.evaluation.feedback
  docker compose run --rm -v "$PWD:/work" -w /work api python -m src.services.evaluation.feedback --append
  ```
- Langfuse traces every step, and the offline baseline plus known gaps are recorded in
  `FIXES.md` section 7.
- Prometheus metrics cover HTTP traffic/latency, rate-limit rejections, degraded/confidence
  search outcomes, search latency, Modal failures/latency/in-flight/queue-wait/backpressure
  rejections, NIM generation latency/empty responses/retries, cache hits/misses/errors,
  agentic request/per-node durations, sources-only fallbacks and deadline expirations, MCP
  tool calls/latency and ingestion job/page outcomes. Alert on sustained search degradation,
  rising agentic fallback or deadline counts, repeated NIM empty responses, Modal busy
  rejections, growing 429s, cache error spikes and failed ingestion jobs; trend `--report`
  outputs (pass rate, recall@50, nDCG@8, skipped tasks) across live runs instead of judging a
  single run in isolation.
- Because Modal is never health-probed (to avoid waking a billed container), infer Modal
  health from degraded search rates, Modal failure counters and duration histograms.
- Deploying with `ENVIRONMENT=staging` or `production` refuses to start unless `debug=false`,
  the database password is non-default, reader/admin keys are distinct and at least 32
  characters, and Airflow admin credentials are non-default. The Airflow UI is bound to
  loopback only and `AIRFLOW__WEBSERVER__EXPOSE_CONFIG=false`.

## Backup and restore

Persistent data lives in the named volumes `paradedb_data` (PostgreSQL 18 data under
`/var/lib/postgresql`) and `redis_data` (disposable cache). Airflow's metadata is in
`airflow_db` inside the same PostgreSQL instance.

**Backup (safe while the stack is running):**

```bash
docker compose exec -T postgres pg_dump -U rag_user -Fc rag_db > rag_db.dump
```

`pg_dump` runs over the container's local socket as the `rag_user` superuser, so it needs no
password prompt. Include `airflow_db` the same way if you want to keep Airflow history.

**Restore into a fresh ParadeDB instance** of the same pinned image:

```bash
docker run -d --name rag-restore \
  -e POSTGRES_DB=rag_db -e POSTGRES_USER=rag_user -e POSTGRES_PASSWORD=<password> \
  paradedb/paradedb:0.27.1-pg18
# wait until: docker exec rag-restore pg_isready -U rag_user -d rag_db

docker cp rag_db.dump rag-restore:/tmp/rag_db.dump

# The image already creates schema paradedb and the vector, pg_search and
# pg_stat_statements extensions in every new database. The dump tries to create
# them again, so skip those TOC entries.
docker exec rag-restore pg_restore -l /tmp/rag_db.dump \
  | grep -v -E 'SCHEMA - paradedb|EXTENSION - (vector|pg_search|pg_stat_statements)|COMMENT - EXTENSION (vector|pg_search|pg_stat_statements)' \
  > toc.list
docker cp toc.list rag-restore:/tmp/toc.list

docker exec rag-restore pg_restore -U rag_user -d rag_db --no-owner --exit-on-error \
  -L /tmp/toc.list /tmp/rag_db.dump
```

Verify with `select count(*)` on `sources`, `documents`, `chunks` and
`select version_num from alembic_version` (should be the current head). BM25 is immediately
usable (`where chunk_text @@@ 'Cerebras'`); embeddings are already stored as `vector(1024)`,
so the restored database works without re-embedding.

Tested 2026-12-15: a dump of the live 2-source corpus restored into a fresh pinned container
with 2 sources, 39 documents, 166 chunks, `alembic_version` `0002_feedback`, and BM25 queries
returning hits.

**Other paths:** a fresh database (`docker compose down -v` then `up`) starts empty: run
`alembic upgrade head` and re-ingest sources (the corpus is re-ingestable). For a cold
volume copy, stop the stack first and copy the `paradedb_data` volume contents; a `pg_dump`
is simpler and works while running.

## Development

```bash
uv run pytest                               # all tests; pytest starts its own ParadeDB container
uv run pytest tests/unit/services/test_modal_client.py -v
uv run ruff check --fix && uv run mypy src/
```

Tests never call Modal: `MODAL__BASE_URL=` makes clients raise `ModalUnavailableError`, and
fakes replace the network. Integration tests under `tests/integration/` need Docker and start a
throwaway ParadeDB container per session, applying Alembic migrations. `mypy` has
`ignore_errors = true`, so a clean run does not mean the types are sound; rely on tests and
review.

More detail lives in `specs/001-engineering-knowledge-base/` (`spec.md`, `plan.md`, `tasks.md`),
`FIXES.md` and `AGENTS.md`. The original course notebooks remain in `notebooks/`.
