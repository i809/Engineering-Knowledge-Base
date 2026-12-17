# Engineering Knowledge Base — End-to-End Run Guide and Audit

Date: 2026-12-17

This document explains how to run the project end to end on a local machine and records
the evaluation, observability, security, performance, and accuracy findings from the
current codebase. It does not replace `README.md`, `FIXES.md`, or the spec under
`specs/001-engineering-knowledge-base/`; those remain the detailed sources of truth.

> **Cost and safety warning**
> - A live search/evaluation call can wake a billed Modal GPU (`Qwen3-Embedding-4B` +
>   `Qwen3-Reranker-4B`) and call the paid NVIDIA NIM endpoint. Confirm before running
>   live evaluations, and always finish with `make modal-down` and verify `Tasks 0`.
> - Never commit `.env`. It is ignored by Git and contains provider keys.
> - T054 (real Claude Code / OpenCode MCP client verification) is intentionally deferred.

---

## 1. Architecture at a glance

| Component | Role | Where it runs |
|---|---|---|
| `api` | FastAPI REST API, 4 uvicorn workers | Docker, host port `8000` |
| `mcp` | Streamable HTTP MCP server, reader/admin bearer keys | Docker, host port `8765` |
| `postgres` | ParadeDB `0.27.1-pg18`: PostgreSQL 18 + pgvector + pg_search (BM25); app DB `rag_db`, Airflow metadata DB `airflow_db` | Docker, internal only |
| `redis` | Answer/query-embedding caches and rate limiter | Docker, internal only |
| `telegram` | Owner-only Telegram bot plus background ingestion worker | Docker, no host port |
| `airflow` | Schedules daily ingestion; runs knowledge-base CLI in `/opt/knowledge-venv` | Docker, host port `8080` |
| Modal | Embeds and reranks on one A10G; scales to zero | Modal Cloud |
| NVIDIA NIM | Server LLM for `/ask`, `/stream`, agentic graph, Ragas judge; never MCP | External API |
| Langfuse | Optional tracing for API, agentic graph, Telegram, evaluation, ingestion | Langfuse Cloud |

Key invariants:

- PostgreSQL/ParadeDB is the only store. Alembic owns the schema; the app never creates
  tables at startup.
- One `SearchService` and one `SourceManager` sit behind API, MCP, Telegram, agentic graph,
  and ingestion.
- Disabled sources never appear in search results.
- If Modal is unreachable, stopped, or over budget, search degrades to BM25-only marked
  `degraded: true` and is not cached or confidence-scored. If only the reranker fails, RRF
  order is returned marked degraded.
- A non-degraded hybrid search whose best rerank score is below
  `RERANKER__LOW_CONFIDENCE_THRESHOLD` returns a no-reliable-answer response without
  calling the LLM or returning citations.

---

## 2. Prerequisites

- Docker with Docker Compose
- Python 3.12 (`>=3.12,<3.13`) and [`uv`](https://docs.astral.sh/uv/)
- A Modal account with the `modal` CLI authenticated for `make modal-up`
- An NVIDIA NIM API key and endpoint
- Optional: Langfuse project keys, Telegram bot token, ingestion provider keys
  (TinyFish, Parallel, Crawl4AI cloud, Exa, LlamaParse)

Install Python dependencies for local commands/tests:

```bash
uv sync
```

---

## 3. Configure `.env`

Start from the example:

```bash
cp .env.example .env
```

Fill in `.env` locally. At minimum:

| Variable | Purpose |
|---|---|
| `POSTGRES_PASSWORD` | Single database password used by compose for app, Airflow, and Postgres. Change from the local default before exposing anything. |
| `AUTH__READER_KEY` / `AUTH__ADMIN_KEY` | Bearer/API keys. Generate with `openssl rand -hex 32`. Reader: search/read/ask/feedback/MCP read tools. Admin: also add/disable sources. If both are empty the REST API is open for local development; the MCP server refuses to start without at least one key. |
| `MODAL__BASE_URL` / `MODAL__API_KEY` | URL of your deployed Modal app and the key matching the Modal secret `models-auth`. |
| `NVIDIA_NIM__API_KEY` | NIM server LLM. Keep endpoint and model as appropriate for your account. |
| `LANGFUSE_ENABLED` / `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | Enable traces. Set `LANGFUSE_ENABLED=false` if you do not want tracing. |
| `TELEGRAM__ENABLED` | `false` by default. With `false`, the Telegram container exits 0 and stays stopped. |
| `INGESTION__*` | Providers without a key are skipped; fetch chain is TinyFish → Parallel → Crawl4AI cloud → local Crawl4AI. Discovery is TinyFish → Exa. |

Notes:

- Compose overrides `REDIS__HOST=redis` and `MCP__HOST=0.0.0.0` inside their containers.
- Compose builds `POSTGRES_DATABASE_URL` and Airflow's metadata connection from
  `POSTGRES_PASSWORD`. If you change the password after the `paradedb_data` volume was
  initialized with a different one, either alter the Postgres role password or start from
  a fresh volume.
- `.env.example` includes Airflow settings such as
  `AIRFLOW__WEBSERVER__EXPOSE_CONFIG=true`; see Security findings before exposing Airflow.

---

## 4. First-time start

### 4.1 Build and start the stack

```bash
docker compose up --build -d
# same as:
# make start
```

### 4.2 Apply database migrations

The API does not create tables at startup. On a fresh database run:

```bash
docker compose run --rm -v "$PWD:/work" -w /work api alembic upgrade head
```

Why the bind mount: the image contains `src/` only; the working tree provides `alembic.ini`,
`tests/`, and a writable place for reports.

On an existing volume where migrations already ran, this is safe and should be the current
Alembic head (the live backup check in `README.md` recorded `0002_feedback`).

### 4.3 Deploy Modal (only when embeddings/reranking are needed)

Modal is billed per second while a GPU container is alive. `modal_app/models_service.py`
uses `min_containers=0`, `max_containers=1`, `scaledown_window=180`, and a single GPU lock
so only one GPU job runs at a time.

One-time secret creation (do not reuse a value you have committed or printed):

```bash
modal secret create models-auth MODELS_API_KEY=<long-random-secret>
```

Put the same value in `.env` as `MODAL__API_KEY`. Then:

```bash
make modal-up        # uv run modal deploy modal_app/models_service.py
make modal-status    # uv run modal app list — Tasks 0 means nothing is billing
```

Copy the deployed HTTPS URL from the deploy output into `MODAL__BASE_URL`, then restart
the API/MCP/Telegram services so they pick it up:

```bash
docker compose up -d api mcp telegram
```

Stop Modal when finished (cold start is expected, roughly 30 s):

```bash
make modal-down      # uv run modal app stop knowledge-models --yes
make modal-status    # verify Tasks 0
```

### 4.4 Verify health and state

```bash
docker compose ps
curl -s http://localhost:8000/api/v1/health
curl -s http://localhost:8765/health
curl -s http://localhost:8080/health
```

Health behavior:

- PostgreSQL down → overall `unhealthy`.
- NIM or Redis unhealthy → overall `degraded`, but API keeps serving.
- Modal is reported only as configured/not configured, never pinged, because a probe would
  wake a billed GPU. Search degrades instead when Modal actually fails.

At the time of this audit, only `mcp`, `postgres`, and `redis` were running; `api` was not.
Start it with `docker compose up -d --build api` (or the full stack) before using the API.

---

## 5. Add and ingest sources

Run CLI commands inside the compose network. The `api` image has the app dependencies.

Add by URL (indexes that page and discovers the rest of the site):

```bash
docker compose run --rm -v "$PWD:/work" -w /work api \
  python -m src.services.ingestion.cli add-url https://cerebras.ai/blog/some-post
```

Add by company name (resolves the official site; the CLI queues it directly, while MCP
returns a confirmation request and requires a follow-up call with the resolved URL):

```bash
docker compose run --rm -v "$PWD:/work" -w /work api \
  python -m src.services.ingestion.cli add-name "Google DeepMind"
```

Process queued jobs locally (blocks until queue empty or `--max-jobs` reached):

```bash
docker compose run --rm -v "$PWD:/work" -w /work api \
  python -m src.services.ingestion.cli work --max-jobs 100
```

Inspect sources:

```bash
docker compose run --rm -v "$PWD:/work" -w /work api \
  python -m src.services.ingestion.cli sources
```

Alternatively:

- Enable the Telegram service (`TELEGRAM__ENABLED=true`, set `TELEGRAM__BOT_TOKEN` and
  `TELEGRAM__OWNER_USER_ID`) so its background worker processes queued jobs, or
- Let Airflow's `knowledge_ingestion` DAG run daily at `06:00` (`0 6 * * *`), or trigger it
  manually from the Airflow UI/CLI.

Ingestion safety checks include public-address validation on redirect hops, approved-domain
restriction, robots.txt handling, and treating page text as data rather than instructions.
Detail pages and diagrams may use configured external providers; a provider with no key is
skipped. See `docs/PROVIDER_TERMS.md` before any commercial/multi-user use.

---

## 6. Use the REST API

Every endpoint except health is under `/api/v1` and uses the `X-API-Key` header. Use the
reader key for read/ask/feedback and the admin key for source mutation if mutation endpoints
are present in your deployment.

Set a shell variable from your own `.env` (do not paste real keys into shared logs):

```bash
export RAG_API_KEY='<your-reader-or-admin-key>'
```

### Health

```bash
curl -s http://localhost:8000/api/v1/health
```

### Hybrid search

```bash
curl -s -X POST http://localhost:8000/api/v1/knowledge/hybrid-search \
  -H "X-API-Key: $RAG_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query":"How does Cerebras serve models quickly?","top_k":5}'
```

Optional filters in the request body include `source_domain`, `content_type`, and
`use_rrf`. Response includes `degraded` and `confidence` (`ok` / `low` / `unknown`).

### Sources

```bash
curl -s -H "X-API-Key: $RAG_API_KEY" http://localhost:8000/api/v1/knowledge/sources
curl -s -H "X-API-Key: $RAG_API_KEY" \
  http://localhost:8000/api/v1/knowledge/sources/cerebras.ai
```

### Plain RAG answer

```bash
curl -s -X POST http://localhost:8000/api/v1/ask \
  -H "X-API-Key: $RAG_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query":"What does Cerebras say about inference throughput?","top_k":3}'
```

### Streaming answer (SSE)

```bash
curl -N -X POST http://localhost:8000/api/v1/stream \
  -H "X-API-Key: $RAG_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query":"Compare the engineering approaches of Cerebras and DeepMind","top_k":5}'
```

### Agentic answer

```bash
curl -s -X POST http://localhost:8000/api/v1/ask-agentic \
  -H "X-API-Key: $RAG_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query":"Compare Cerebras and DeepMind inference engineering trade-offs","top_k":5}'
```

The agentic path performs a scope check, sub-question split, shared search, relevance
grading, optional retry/rewrite, and a grouped answer with trade-offs and suggestions.
Response includes `reasoning_steps`, `retrieval_attempts`, optional `rewritten_query`, and
`trace_id` when Langfuse is configured.

### Feedback

```bash
curl -s -X POST http://localhost:8000/api/v1/feedback \
  -H "X-API-Key: $RAG_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"trace_id":"<trace-id-from-response>","score":1.0,"comment":"helpful"}'
```

Feedback stores score, comment, question, answer, sources, and trace ID in PostgreSQL;
sending the score to Langfuse is best effort.

---

## 7. Use the MCP server

- URL: `http://127.0.0.1:8765/mcp`
- Auth: `Authorization: Bearer <AUTH__READER_KEY or AUTH__ADMIN_KEY>`
- Health: `http://127.0.0.1:8765/health`
- Five tools:
  - Reader: `search_documents` (1–4 sub-questions, optional `source`), `get_document`,
    `list_sources`
  - Admin only: `add_source`, `disable_source`

`search_documents` returns passages with title, URL, source domain, heading, text, and
rerank score, plus `low_confidence` / `degraded` flags. MCP never calls the server LLM.

Generic MCP client configuration (exact JSON shape varies by client; T054 real Claude
Code/OpenCode verification is deferred):

```json
{
  "mcpServers": {
    "engineering-knowledge-base": {
      "type": "http",
      "url": "http://127.0.0.1:8765/mcp",
      "headers": {
        "Authorization": "Bearer <reader-or-admin-key>"
      }
    }
  }
}
```

If clients reach the MCP server by a non-loopback hostname, set `MCP__PUBLIC_URL` to that
client-facing URL (compose defaults to `http://127.0.0.1:8765/mcp`) so the transport
host allowlist accepts the request. The server refuses to start unless at least one auth
key is set.

From this repo, the live evaluation harness can exercise MCP tools when
`AUTH__READER_KEY` is set.

---

## 8. Run the Telegram bot

Set in `.env`:

```dotenv
TELEGRAM__ENABLED=true
TELEGRAM__BOT_TOKEN=<bot-token>
TELEGRAM__OWNER_USER_ID=<your-numeric-telegram-user-id>
```

Then start/restart the `telegram` service:

```bash
docker compose up -d telegram
docker compose logs -f telegram
```

Behavior:

- Only the configured owner user ID is served. Owner ID `0` or unset refuses everyone
  (fail closed).
- Commands: `/start`, `/help`, `/sources`, `/add`, `/remove`, `/enable`, `/delete`, `/jobs`.
- Free text asks the agentic graph; answers include 👍/👎 feedback buttons that store
  feedback with the trace ID.
- With `TELEGRAM__ENABLED=false` the container exits 0 on purpose and stays stopped because
  its restart policy is `on-failure`.

---

## 9. Run Airflow (scheduled ingestion)

Airflow is built from `airflow/Dockerfile` with its own virtualenv `/opt/knowledge-venv`
(the knowledge-base code needs SQLAlchemy 2; Airflow 2.10.3 pins SQLAlchemy 1.4). Its
metadata lives in the separate `airflow_db` database created by `airflow/init-db.sql`.

- UI: `http://localhost:8080`
- DAG: `knowledge_ingestion`, schedule `0 6 * * *`, `max_active_runs=1`, `catchup=False`
- Tasks run through the ingestion CLI:
  - `queue_sources`: `enqueue-all`
  - `run_jobs`: `work`
  - `report`: `sources`

Trigger it manually from the UI or CLI. The entrypoint requires non-default
`AIRFLOW_ADMIN_USERNAME`/`AIRFLOW_ADMIN_PASSWORD`, creates or updates that admin account,
and deletes any legacy `admin` user. The UI binds to `127.0.0.1:8080` with
`AIRFLOW__WEBSERVER__EXPOSE_CONFIG=false`.

---

## 10. Evaluation

### 10.1 Offline tests

```bash
uv run pytest
uv run ruff check --fix
uv run mypy src/
```

- `pytest` uses `.env.test` (see `pyproject.toml`) and `asyncio_mode = auto`.
- Tests set `MODAL__BASE_URL=` so clients raise `ModalUnavailableError`; tests never call
  Modal.
- Integration tests under `tests/integration/` require Docker and start a throwaway
  ParadeDB container per session, applying Alembic migrations. Without Docker they are
  skipped, not failed.
- Latest offline gate (2026-12-17, Phases 1-4): `549 passed`, Ruff clean, mypy clean in 120
  source files. (`mypy` has `ignore_errors = true`, so a clean mypy run is not a soundness
  proof.)

### 10.2 Live evaluation suite

Seed tasks live in `tests/eval/tasks.yaml` (26 tasks: 14 `regression`, 12 `capability`).
The runner is code-based first: recall@50, nDCG@8, company spread/caps, citation validity,
tool/source actions. Ragas judging (`--judge`) is optional and uses the server LLM +
Modal embeddings for faithfulness and answer relevancy.

Run inside the compose network:

```bash
# Full suite
docker compose run --rm -v "$PWD:/work" -w /work api \
  python -m src.services.evaluation.cli

# Targeted subset with judge
docker compose run --rm -v "$PWD:/work" -w /work api \
  python -m src.services.evaluation.cli --id R009 --id C003 --judge \
  --report tests/eval/last-run.json
```

Flags:

- `--set all|regression|capability`
- `--id TASK` (repeatable)
- `--limit N`
- `--top-k K` (default 8)
- `--judge`
- `--allow-mutations` (source add/toggle/delete tasks; run only when no ingestion worker is
  active)
- `--tasks PATH`, `--report PATH`, `--no-report`

Write failures as eval candidates (opt-in `--append`):

```bash
docker compose run --rm -v "$PWD:/work" -w /work api \
  python -m src.services.evaluation.feedback
docker compose run --rm -v "$PWD:/work" -w /work api \
  python -m src.services.evaluation.feedback --append
```

### 10.3 Current evaluation evidence and gaps

- **Post-fix live gate (T080):** two sequential runs of
  `R009/C003/C005/C006/R014` both passed **5/5**
  (`/tmp/opencode/t080-eval-fixed-run3.json`, `...run4.json`).
- **Fixes behind that gate:**
  - `ef10258`: rerank tokenization now preserves the assistant suffix when truncating long
    documents; R009 (Cerebras blog listing) was scoring 0.892 falsely and is now low
    confidence as expected.
  - `b238921`: removed tiny per-node NIM `max_tokens` caps (guardrail 200, split 300,
    rewrite 120) so reasoning calls use the configured 4096 budget; C003 now splits into
    four sub-questions and satisfies multi-company checks.
- **Full suite is stale:** `tests/eval/last-run.json` is from 2026-12-13 with
  `17 passed / 4 failed / 5 skipped` (recall@50 0.9, nDCG@8 0.9574). Failures were R009,
  C003, C005, C006. Only the 5-task gate was re-run after the fixes.
- **Skipped tasks:** C001, C002, C012 require at least three sources and were skipped on
  the recorded corpus; C008/C009 need `--allow-mutations` because they mutate sources.
- **Judge coverage is thin:** only C002, C003, C012 request LLM judging; the rest pass on
  code checks alone.
- **Important false-positive risk:** in both T080 runs, C003 took ~454 s and ~498 s, logged
  `Answer generation failed, returning sources only`, and still passed because sources-only
  fallback satisfied the check. A failed answer generation can therefore look green.

---

## 11. Observability (Langfuse)

Enable tracing in `.env`:

```dotenv
LANGFUSE_ENABLED=true
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com   # or https://us.cloud.langfuse.com
LANGFUSE_DEBUG=false
```

Observed instrumentation:

- API `/ask`, `/stream`: request traces, retrieval spans, generation spans, Modal cost and
  token/latency metadata.
- Agentic graph: guardrail/split/search/grade/generate/rewrite steps traced.
- Telegram: request trace per owner question; feedback callback stores feedback in
  PostgreSQL and attempts a Langfuse score.
- Evaluation harness and ingestion/job worker: tracer passed through.
- Feedback fields are stored in PostgreSQL.
- `LangfuseTracer` scrubs secret-named keys and secret-looking values (`Bearer ...`,
  `sk-...`, `nvapi-...`) before sending anything. Compose no longer forces
  `LANGFUSE_DEBUG=true`; enable it only temporarily when debugging SDK logs.
- Tracing failures are swallowed/best effort; search and API behavior does not depend on
  Langfuse.

Status (2026-12-17): gaps 1-3 below are implemented and committed locally only (not pushed):
MCP `mcp.<tool>` Langfuse spans, request IDs/JSON logs, and Prometheus metrics at `/metrics`
(including agentic node/request deadlines and Modal admission/backpressure); gaps 4-5 remain
operational guidance.

Gaps found:

1. **MCP server has no Langfuse wiring.** `search_documents`, `get_document`,
   `list_sources`, `add_source`, `disable_source` are traced in evaluation only through
   the harness, not in `src/services/mcp/server.py`.
2. **No metrics endpoint / Prometheus / OpenTelemetry metrics.** There are no counters or
   histograms for request rate/errors/latency, degraded rate, cold-start timeouts, rerank
   latency, NIM latency/token usage/finish reasons, cache hit rate, or 429s.
3. **No structured logging or request IDs.** Logs are plain text; API 500/SSE errors and
   health messages may carry raw exception text. There is no correlation ID propagation
   from request to Langfuse trace to logs.
4. **No SLOs, alerts, or dashboards over eval reports.** `last-run.json` is not trended;
   nobody is alerted on generation-failed fallbacks, a rising `degraded` rate, or repeated
   low-confidence evals. There is also no dashboard for feedback volume/score trends.
5. Modal is intentionally not health-probed (would cost money). Observability must infer
   Modal health from search degradation and failure logs rather than a liveness probe.

---

## 12. Audit: Evaluation

### Strengths

- Tasks are split into regression vs capability, mark interface per task, and record the
  real failure each regression guards against.
- Grades stored URLs; checks company spread/caps, citations, tool calls, source actions,
  and skip conditions. Skipped tasks are never counted as passed.
- Code checks run before optional Ragas judging; judge spot checks are documented in
  `tests/eval/judge-spot-checks.md`.
- Live harness exercises the real services; no Modal calls in unit tests.

### Findings and recommendations

1. **Refresh and lock down the full live suite (P0).** After the T080 fixes, run the full
   26-task suite (owner approval needed for paid calls) and commit the fresh report. Make a
   release gate that requires the full suite, not only a 5-task subset. Add a recurring
   (e.g., nightly/weekly) live eval run with explicit budget/cost limits.
2. **Fail on answer-generation fallback (P0).** C003 passed despite `Answer generation
   failed, returning sources only`. Add a `degraded`/`answer_generation_failed` field to
   agentic responses, fail the task (or mark it degraded/retry) when that happens, and
   investigate why NIM returned empty output after ~450–500 s in both runs.
3. **Close skip gaps (P1).** Add enough enabled sources so C001, C002, C012 are not skipped,
   and run mutation tasks in an isolated environment with `--allow-mutations` and no
   ingestion worker. Track skip count as a release metric.
4. **Expand coverage toward 50–100 tasks (P1).** Add tasks from real feedback and
   production failures: no-answer/out-of-scope hard negatives, exact identifiers/version
   strings, multi-company trade-offs requiring both sides, citation faithfulness, source
   add/disable/delete, MCP tool behavior, reader-vs-admin 403, cache staleness after source
   changes.
5. **Use LLM judging selectively with guardrails (P1).** Add `--judge` to a broader but
   budgeted sample, keep manual spot checks, and record faithfulness/relevancy alongside
   code metrics. Judge scores must never hide code-check failures.
6. **Calibrate thresholds on labeled data (P1/P2).** `RERANKER__LOW_CONFIDENCE_THRESHOLD`
   (0.3), `VECTOR_SEARCH__RRF_CANDIDATES` (20 vs prior 50), and `top_k` defaults need
   tuning against labeled relevance, not only stability/overlap checks.

---

## 13. Audit: Observability

Status (2026-12-17): recommendations 1-3 are implemented and committed locally only (not
pushed); 4-5 remain
operational improvements. MCP tools are traced as `mcp.<tool>` spans (scrubbed input,
result summary, latency, error level), request IDs propagate through SSE and JSON logs,
and Prometheus `/metrics` exposes bounded-label metrics on the API and MCP processes.
Alert/eval-trend guidance is recorded in `FIXES.md` section 7. No live paid evaluation or
dashboard deployment was performed.

### Strengths

- Langfuse is wired through API, streaming, agentic graph, Telegram, evaluation, and
  ingestion.
- Secrets are scrubbed before trace export.
- Feedback is persisted in PostgreSQL, so it survives Langfuse outages.
- Health endpoint separates DB (fatal) from NIM/Redis (degraded) and deliberately avoids
  waking Modal.

### Findings and recommendations

1. **Trace MCP server operations (P1).** Add Langfuse spans for MCP tool calls with query,
   source filter, result count, degraded/low-confidence flags, latency, and tool errors.
   Never trace bearer tokens; reuse the existing scrubber.
2. **Add request IDs and structured JSON logs (P1).** Middleware to generate/propagate a
   request ID; include it in responses, logs, Langfuse metadata, and error messages. Redact
   API keys and tokens in logs.
3. **Add metrics and alerting (P1).** At minimum: HTTP request latency/error rate, 429
   count, degraded search rate, Modal timeout/cold-start failures, rerank latency, NIM
   latency and empty-generation count, cache hit ratio, ingestion job failure counts.
   Alert on generation fallback spikes and sustained degradation.
4. **Trend eval and feedback (P2).** Persist/export reports to a dashboard; track pass rate,
   recall@50, nDCG@8, faithfulness, judge sample size, skipped tasks, and cost per query.
   Add feedback score/comment trend views.
5. **Reduce trace noise/cost safely (P2).** Turn off `LANGFUSE_DEBUG` outside local dev,
   sample high-volume paths if needed, and keep flush intervals bounded.

---

## 14. Audit: Security

### Strengths

- API auth uses constant-time comparison (`secrets.compare_digest`) with reader/admin
  scopes; admin-only source mutations return 403 for reader keys.
- MCP uses constant-time bearer key verification with read/admin scopes and an explicit
  transport host allowlist; refuses to start without keys.
- Telegram owner check fails closed when owner ID is unset.
- Langfuse scrubber removes secret-named keys and secret-looking values.
- Ingestion has SSRF protections (public-address checks on hops), approved-domain checks,
  robots.txt enforcement, and treats fetched text as data not instructions.
- `.env` is gitignored; `.env.example` has placeholders/defaults only. Tests cover auth,
  rate limiting, SSRF, Langfuse scrubbing, and degradation behavior.

### Findings and prioritized fixes

| Severity | Finding | Where | Recommendation |
|---|---|---|---|
| High (if Airflow port exposed) | Airflow creates a default `admin/admin` user on start and publishes port `8080`; `.env.example` also sets `AIRFLOW__WEBSERVER__EXPOSE_CONFIG=true`. | `airflow/entrypoint.sh`, `compose.yml`, `.env.example` | Require env-provided admin username/password (or create user manually), bind to `127.0.0.1` by default or place behind TLS/auth proxy, set `AIRFLOW__WEBSERVER__EXPOSE_CONFIG=false`, and avoid exposing port 8080 publicly. |
| Medium | Legacy DAG hardcodes the database password `rag_password`. | `airflow/dags/hello_world_dag.py` | Remove the legacy example DAG or read connection from Airflow connection/env; do not keep credentials in DAG source. |
| Medium | API error handlers leak raw exception text in HTTP 500 and SSE error responses; health endpoint returns raw exception messages from DB/NIM checks. | `src/routers/ask.py`, `src/routers/agentic_ask.py`, `src/routers/ping.py` | Log full exception server-side with request ID; return generic client messages and stable error codes. Avoid exposing driver/connection details in health. |
| Medium | Rate limiter keys buckets by the raw `x-api-key` header before authentication, so a caller can rotate arbitrary header values to bypass per-client limits and create many Redis entries; the raw key is also stored as the Redis key name. | `src/middlewares.py` | Rate-limit by verified identity (or hashed key) and fall back to trusted client IP for unauthenticated/invalid requests; normalize/validate header; consider using hashed key prefixes in Redis. |
| Medium | Published host ports (`8000`, `8765`, `8080`) use plain HTTP; API keys/bearer tokens travel in clear text beyond localhost. OpenAPI/docs are exempt from rate limiting. | `compose.yml`, `src/middlewares.py` | Document localhost-only use; for shared/production deployment put a TLS reverse proxy in front, restrict firewall exposure, disable docs/openapi or protect them, and terminate auth/rate limiting at the edge if needed. |
| Low (local default) | Compose and `.env.example` fall back to `rag_password`; `src/config.py`, `alembic.ini`, and notebooks contain the demo password; API is open if both auth keys are empty. | `.env.example`, `compose.yml`, `src/config.py`, `alembic.ini`, notebooks | Keep local defaults clearly marked dev-only; enforce non-default DB password and non-empty auth keys in staging/production; rotate any keys that may have been shared. |
| Low / deliberate tradeoff | Rate limiter fails open if Redis is unavailable (logs a warning). | `src/middlewares.py` | Availability-first behavior is intentional for local ops; for paid LLM exposure add edge/circuit-breaker protection and alert on Redis outages. |

Status (2026-12-17): the High/Medium code fixes in this table are implemented and committed
locally only (not pushed), covered by offline tests: env-required Airflow admin credentials with
non-default values, loopback-only Airflow port, `EXPOSE_CONFIG=false`, legacy hardcoded
DAG removed, generic API/SSE/health errors with server-side logging, hashed/verified
rate-limit identities with IP fallback, and a staging/production settings guard. Local
`.env` was updated safely without printing secrets. Remaining owner-gated items: TLS/reverse
proxy and docs exposure for any non-local deployment, secret scan/rotation, provider-terms
decision, and live paid runs.

Additional notes:

- Provider terms (`docs/PROVIDER_TERMS.md`): the owner accepted personal single-owner use;
  Parallel Extract is flagged HIGH risk for a sold product because its output is stored in
  the index; Exa is MEDIUM; TinyFish, LlamaParse, and NVIDIA NIM terms are unchecked. Revisit
  before any multi-user or commercial deployment.
- Secrets hygiene: do a secret scan/rotation pass before release; T080 gate explicitly
  deferred the release secrets check and provider-terms decision.

---

## 15. Audit: Performance

### Measured evidence (T080, 2026-12-16/17)

- Modal cold start: **28.7 s** (fits the 180 s timeout; interactive search waits for it).
- GPU peak during benchmark: **15.1 GB of 22.08 GB**.
- Query embedding (warm): **p50 599 ms, p95 619 ms**.
- Rerank 50 documents: **mean 3.93 s** (dominant warm-path cost).
- Rerank `max_length=1024` mean **4.30 s**; `max_length=512` mean **3.97 s**; top-5
  overlap **1.00** against 1024. Default remains 1024 because the live eval gate did not
  pass at that time and only overlap was measured.
- Passage embedding: 64 passages mean **4.78 s** (~75 ms/chunk); GPU cost estimate
  **$0.0206 per 1,000 chunks**.
- Concurrency stress: 4 concurrent rerank + 2 concurrent embed requests all returned
  HTTP 200; rerank 70.8–81.0 s, embed 50.0–82.0 s; GPU peak **20.22 / 22.08 GB**, no OOM.
- Configuration: one A10G, `min_containers=0`, `max_containers=1`,
  `scaledown_window=180`, single `threading.Lock` around GPU work.
- Snapshot benchmark (T077): unstable (second snapshot creation stalled >600 s); not
  enabled. Dynamic batching (T078): not added because bursts were not measured.
- Multi-query optimization already present: `EmbeddingsClientWrapper.embed_queries` batches
  missing sub-question embeddings in one model call; `ModalModelsClient.rerank_batch` sends
  up to 8 rerank groups; `SearchService` uses the batch path while preserving balancing,
  confidence, degradation, and cost.
- RRF candidates default 20 (was 50): warm search 3.6 s vs 6.6 s mean; top-5 unchanged;
  rerank scores slightly lower (+0.05 mean for 50) with no labeled set to prove quality
  impact.
- Agentic latency is the largest outlier: C003 took **454 s** and **498 s** in post-fix
  runs, including failed answer generation. Phase 4 bounds new requests with a 300 s
  end-to-end deadline and returns a flagged degraded sources-only fallback on exhaustion.

Status (2026-12-17, Phase 4 offline hardening, committed locally only): the 300 s
`AGENTIC__TIMEOUT_SECONDS` end-to-end deadline, per-node/request duration metrics and
deadline-exceeded counter, degraded sources-only fallback, and per-process Modal admission
limits (`MODAL__MAX_CONCURRENT_REQUESTS=2`, `MODAL__QUEUE_TIMEOUT_SECONDS=5`; busy fails to
BM25 without cooldown) are implemented and covered by the 549-test offline gate. Live
latency/budget validation, rerank `max_length`/candidate-pool tuning, warm-GPU policy, cache
TTL changes and dynamic batching remain pending live labeled evidence or owner approval.

### Bottlenecks and recommendations

1. **Agentic latency and reliability (P0/P1).** A single ask can take ~7–8 minutes, with
   multiple sequential NIM calls (guardrail, split, rewrite, grade, generate) and a 300 s
   default NIM timeout. Instrument per-node latency, add a bounded end-to-end time budget
   and cancellation, avoid retries that re-run expensive LLM calls without budget, and
   investigate empty generation responses/finish reasons. This is both performance and
   accuracy risk.
2. **MCP search batches poorly (P1).** `search_documents` loops over each sub-question and
   calls `search_service.search([question])` separately, so it misses the batched
   embedding/rerank path and repeats warm/cold overhead, and does not balance across
   sub-questions. Refactor it to call the shared multi-query `SearchService` path once
   (preserving per-question output and `top_k` limits) so one round-trip batch handles
   embeddings/reranks.
3. **Reranking dominates warm search (P1/P2).** Rerank 50 docs ~3.93 s (and ~20 candidates
   already reduced latency). Measure `max_length` 512 vs 1024 on a labeled eval (not only
   top-5 overlap) before lowering the cap. Consider fewer candidates only if recall holds.
   Keep cost/latency guardrails.
4. **Single-GPU concurrency ceiling (P1/P2).** Peak memory reached 20.22/22.08 GB under
   stress; more concurrency risks OOM. Keep the lock unless dynamic batching is measured
   and justified, add queueing/backpressure or request timeouts at the edge, and monitor
   memory headroom. Changing `max_containers` or keeping GPU warm increases cost; only do
   so with owner approval and traffic data.
5. **Cold start UX (P2).** 28.7 s cold start is acceptable under the 180 s budget but poor
   for interactive use. Options to evaluate with cost data: keep a warm container during
   business hours (costs money), pre-warm on demand, or accept BM25 degraded response and
   retry once Modal is warm. Do not reintroduce short timeouts or silent fallbacks that hide
   cold starts.
6. **Cache effectiveness (P2).** Exact-match answer cache (6 h TTL, corpus-version aware)
   and query-embedding cache only help repeated queries. Add cache hit/miss metrics before
   tuning TTLs or adding embedding caches.

---

## 16. Audit: Accuracy

### Current accuracy picture

- Retrieval quality on the stale full run was recall@50 0.9 and nDCG@8 0.9574, but only
  17/26 tasks passed at that time and the 5-task post-fix gate hides the full picture.
- R009 was a real reranker tokenization bug: long chunks lost the assistant suffix and
  received meaningless high scores. Fixed by truncating only the document body and always
  preserving the suffix; a regression test exists (`tests/unit/test_rerank_tokenization.py`).
- C003 exposed NIM token-budget truncation: hardcoded caps forced empty reasoning output,
  collapsing to one query/one company. Fixed by using the configured 4096 budget, but
  post-fix runs still show empty generation failures and sources-only fallbacks.

### Recommendations

Status (2026-12-17): recommendation 1's code path is implemented (`answer_generation_failed`
propagated and treated as non-passing in eval, plus `degraded`/metrics and a bounded NIM
empty-response retry that does not retry `finish_reason="length"`), and recommendation 3 is
implemented (MCP batched multi-query search through the shared `SearchService` with
per-sub-question groups). Recommendations 2/4-6 still need an owner-approved live run or
follow-up work.

1. **Make answer generation failures visible and non-passing (P0).** See Evaluation #2.
   Track `finish_reason=length`, empty content, timeout, and fallback counts; retry once
   with a smaller/clarified prompt if budget allows, and return an explicit degraded answer
   signal.
2. **Refresh full eval and calibrate thresholds (P0/P1).** Run all 26 tasks with judge on
   an approved budget. Use labeled relevance to tune `low_confidence_threshold` (0.3),
   rerank candidate pool (20 vs 50), `max_length`, and chunk size/overlap (600/100).
3. **Improve MCP retrieval parity (P1).** Batch sub-questions and apply cross-subquestion
   balancing/coverage similar to agentic search; currently MCP loops separately and may
   under-cover multi-company questions even though it is the primary CLI-client path.
4. **Add grounding and citation checks (P1).** Verify every cited URL is in stored
   enabled sources, answers contain claim-level support for cited chunks, and no-answer
   paths do not call the LLM. Use Ragas faithfulness/relevancy on a sampled budget with
   human spot checks.
5. **Harden retrieval against false positives (P1/P2).** Keep the R009-style regression
   tests for long chunks and suffix preservation; add adversarial/no-answer queries and
   exact-term tests. Revisit chunking headings/section boundaries if long blog listings
   still score falsely.
6. **Close the eval feedback loop (P2).** Promote real feedback failures into
   `tasks.yaml` with `--append`, deduplicate by task id, and keep regression set growing
   without weakening existing expectations.

---

## 17. Prioritized action plan

Status (2026-12-17): Phases 1-4 are implemented and committed locally only (not pushed),
with P0 items 1, 2 and 4 and P1 items 1-3 verified by the 549-test offline gate. Phase 4
adds the bounded 300 s agentic deadline, per-node/request metrics and degraded fallback,
plus per-process Modal admission/backpressure (fail-fast BM25 without cooldown). Dynamic
batching is still not added. P0 item 3 (live full eval), P0 item 5 (secret scan/rotation
and provider decision), P1 items 4-5, and P2 items 1 and 3-5 remain owner-gated or
follow-up work; P2 item 2's app-level backpressure is done.

### P0 — before trusting the system or sharing it

1. Change Airflow default `admin/admin`, restrict port `8080`, disable config exposure;
   remove hardcoded DB password from legacy DAG.
2. Stop exposing raw exception text from API/SSE/health responses.
3. Run the full live evaluation (owner-approved budget), confirm no regressions, and store
   a fresh report; stop Modal (`make modal-down`, verify `Tasks 0`) afterwards.
4. Make answer-generation fallback fail eval tasks / surface degraded status; investigate
   C003 empty-generation timeouts.
5. Rotate any real keys that may have been shared; verify `.env` is untracked before release.

### P1 — quality and operability

1. Rate-limiter identity hardening (verified key hash or trusted IP, not raw header).
2. MCP Langfuse tracing + batched multi-query shared search path.
3. Structured JSON logs, request IDs, Prometheus/OpenTelemetry metrics, alerts on
   degradation/fallback/429/NIM failures.
4. Expand eval coverage and judging; test source mutation tasks and third-source tasks.
5. Tune rerank `max_length`/pool and low-confidence threshold only on labeled eval data.

### P2 — optimization after evidence

1. Revisit Modal snapshots or warm policy with real traffic/cost data; keep
   `min_containers=0` unless owner approves cost.
2. Dynamic batching/backpressure if concurrent burst traffic is measured.
3. Eval/feedback trend dashboards and cost-per-query reporting.
4. Evaluate chunking/retrieval tuning (RRF pool 50 vs 20, top_k defaults) on a larger
   labeled set.
5. Revisit provider terms (Parallel high risk, Exa medium, TinyFish/LlamaParse/NIM
   unchecked) before any multi-user/commercial use; complete T054 real MCP client check.

---

## 18. Backup and restore

Persistent data is in named volumes `paradedb_data` and `redis_data` (cache is disposable).
`airflow_db` lives in the same PostgreSQL instance.

Backup while running:

```bash
docker compose exec -T postgres pg_dump -U rag_user -Fc rag_db > rag_db.dump
```

Restore into a fresh ParadeDB instance of the same pinned image (`paradedb/paradedb:0.27.1-pg18`):

```bash
docker run -d --name rag-restore \
  -e POSTGRES_DB=rag_db -e POSTGRES_USER=rag_user -e POSTGRES_PASSWORD=<password> \
  paradedb/paradedb:0.27.1-pg18
# wait until: docker exec rag-restore pg_isready -U rag_user -d rag_db

docker cp rag_db.dump rag-restore:/tmp/rag_db.dump

docker exec rag-restore pg_restore -l /tmp/rag_db.dump \
  | grep -v -E 'SCHEMA - paradedb|EXTENSION - (vector|pg_search|pg_stat_statements)|COMMENT - EXTENSION (vector|pg_search|pg_stat_statements)' \
  > toc.list
docker cp toc.list rag-restore:/tmp/toc.list

docker exec rag-restore pg_restore -U rag_user -d rag_db --no-owner --exit-on-error \
  -L /tmp/toc.list /tmp/rag_db.dump
```

Verify with row counts on `sources`, `documents`, `chunks`, and
`select version_num from alembic_version`. BM25 works immediately; stored vectors use
`vector(1024)` so no re-embedding is needed. Airflow metadata can be dumped the same way
from `airflow_db`.

For a fresh empty database: `docker compose down -v`, bring the stack up, run Alembic, and
re-ingest sources.

---

## 19. Troubleshooting

| Symptom | Check / fix |
|---|---|
| API not responding on `localhost:8000` | `docker compose ps`; ensure `api` is running (`docker compose up -d api`), then `docker compose logs api`. |
| Empty or error on search after fresh DB | Run Alembic migration inside compose: `docker compose run --rm -v "$PWD:/work" -w /work api alembic upgrade head`. |
| Postgres auth failure after changing `POSTGRES_PASSWORD` | Existing `paradedb_data` still has the old password. Alter role password as `rag_user` or recreate the volume (data loss). |
| Search returns `degraded: true`, BM25-only | Modal is cold/stopped/unreachable, exceeded the 180 s budget, all Modal admission slots were busy past `MODAL__QUEUE_TIMEOUT_SECONDS` (that search fails fast to BM25 without starting cooldown), or reranker failed. Deploy `make modal-up`, set `MODAL__BASE_URL`/`MODAL__API_KEY`, restart API; wait for ~30 s cold start. Check `make modal-status`. |
| First search slow (~30 s) | Expected Modal cold start; do not shorten the timeout. |
| Reranker failure alone | Returns RRF order marked degraded; check Modal logs and `make modal-status`. |
| Redis down | Cache disabled and rate limiter fails open; check `docker compose logs redis`. |
| NIM down | `/ask`/agentic fail or fall back; Telegram returns sources without an answer; MCP search still works. Check NIM key, endpoint, model, and timeout. |
| Agentic returns sources only (`degraded=true`, `answer_generation_failed=true`) | The `AGENTIC__TIMEOUT_SECONDS` (default 300 s) deadline expired or NIM timed out; the internal trace/state records `budget_exhausted`. Check `rag_agentic_deadline_exceeded_total`, `rag_agentic_node_duration_seconds` and NIM/Modal latency. A sources-only fallback does not count as a passing eval task. |
| MCP container exits at startup | Both `AUTH__READER_KEY` and `AUTH__ADMIN_KEY` are empty. Set at least one key and restart. |
| MCP client rejected / host error | Ensure client URL matches `MCP__PUBLIC_URL` host (compose default `http://127.0.0.1:8765/mcp`); if using a non-loopback hostname set `MCP__PUBLIC_URL` and restart MCP. |
| Telegram container stopped | `TELEGRAM__ENABLED=false` exits cleanly on purpose. Set enabled plus bot token and owner ID. |
| Tests skipped | Integration tests need Docker; check Docker daemon. |
| Airflow login/PID issues | `airflow/entrypoint.sh` requires `AIRFLOW_ADMIN_USERNAME`/`AIRFLOW_ADMIN_PASSWORD`, creates or updates that admin, and deletes any legacy `admin`; ensure `airflow_db` exists (on an existing volume, restart the Airflow container to apply the entrypoint cleanup). Airflow uses its own virtualenv `/opt/knowledge-venv`. |
| Live eval is slow/expensive | It calls paid Modal/NIM. Use `--id`, `--limit`, `--set`, and budget approval; stop Modal with `make modal-down` and verify `Tasks 0`. |

---

## 20. Verification status and owner gates

- No new live Modal/NIM evaluation or paid API calls were made for this work.
- Phases 1-4 (security, evaluation/accuracy, observability, offline performance/reliability
  hardening) are implemented and committed locally only; not pushed.
- Latest offline gate (2026-12-17): `uv run pytest` 549 passed; focused Phase 4 set 122
  passed; `uv run ruff check` clean; `uv run mypy src/` clean in 120 source files;
  `git diff --check` clean; `bash -n airflow/entrypoint.sh` OK; Airflow 2.10.3 CLI commands
  for user list/reset-password/delete verified in the built image. All Phase 1-3
  observability and security tests are included in the final 549-test run.
- Local `.env` was updated without displaying secrets: `AIRFLOW__WEBSERVER__EXPOSE_CONFIG=false`
  and generated non-default local Airflow admin credentials. Docker state was not changed
  for this verification; no Modal deployment was made (last known Modal state: stopped,
  `Tasks 0`).
- Evidence reused from earlier work:
  - T080 post-fix live gate 5/5 twice and benchmark numbers recorded in `FIXES.md`;
  - Docker state at audit time (`mcp`, `postgres`, `redis` running; `api` not running).
- Remaining owner-gated items:
  - T054 real Claude Code / OpenCode MCP verification (deferred);
  - full live evaluation and Phase 5 pre-live/live verification (stack/config refresh,
    purge/verify legacy Airflow admin on the existing volume, loopback Airflow and
    `EXPOSE_CONFIG=false`, health/migrations, at least 3 enabled sources, ingestion worker
    stopped, full 26-task eval with `--allow-mutations` and `--judge` under an approved
    budget, and the live add -> ingest -> search/ask/stream/agentic/MCP/feedback ->
    disable/remove cycle; skipped or `answer_generation_failed` fallbacks must not count as
    passing);
  - live-evidence decisions on rerank `max_length`/candidate pool, warm-GPU/cost policy,
    cache TTL/new caches, dynamic batching, provider-terms and secrets rotation;
  - any push of local commits unless explicitly approved;
  - any paid Modal deployment/benchmark/eval run, followed by `make modal-down` and
    verification of `Tasks 0`.
