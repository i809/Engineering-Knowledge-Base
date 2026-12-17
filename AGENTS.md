# AGENTS.md

Engineering knowledge base for cross-company engineering content, mid-migration from an
arXiv paper curator. Legacy arXiv/OpenSearch/Jina/Ollama code still exists and is being
removed phase by phase. Do not build new behavior on legacy paths.

## Sources of truth

Read these before changing behavior, in this order:
- `.specify/memory/constitution.md` - binding principles (search services, storage, models,
  degradation, ingestion safety, providers, test-first).
- `specs/001-engineering-knowledge-base/spec.md`, `plan.md`, `tasks.md` - current spec, design,
  and per-task progress. Update `tasks.md` checkboxes when a task is finished.
- `FIXES.md` - detailed implementation plan, phases, failure table, cost notes.
- `README.md` documents the current system (quick start, ports, interfaces, evaluation,
  backup/restore); `CLAUDE.md` points back to this file. Trust the code and the spec files
  above.

## Commands

```bash
uv sync                                     # install (Python 3.12 only, >=3.12,<3.13)
uv run pytest                               # all tests; pytest loads .env.test
uv run pytest tests/unit/services/test_modal_client.py -v   # one file
uv run ruff check --fix && uv run mypy src/  # lint (ruff line-length is 130, not 88)
docker compose run --rm -v "$PWD:/work" -w /work api alembic upgrade head   # schema migrations
docker compose up -d postgres redis          # local dependencies
make modal-up | modal-status | modal-down    # Modal GPU service lifecycle
```

PostgreSQL and Redis are not published on the host (T065), so `localhost:5432` is gone. Anything
that talks to them - migrations, the evaluation harness, ad-hoc scripts - runs inside the compose
network against the working tree:

```bash
docker compose run --rm -v "$PWD:/work" -w /work api python -m src.services.evaluation.cli
docker compose run --rm -v "$PWD:/work" -w /work api alembic upgrade head
```

The image only ships `src/`, so the bind mount is what gives the container `tests/eval/tasks.yaml`
and a place to write `tests/eval/last-run.json`. Tests are unaffected: `pytest` starts its own
throwaway ParadeDB container.

`mypy` is configured with `ignore_errors = true`, so a clean run does not mean the types are
sound; rely on tests and review.

## Modal is billed per second - the biggest gotcha

- `modal_app/models_service.py` runs Qwen3-Embedding-4B + Qwen3-Reranker-4B on one A10G.
  Deploying, calling, or live-testing it costs real money and is an outward-facing action:
  confirm with the owner first, and always `make modal-down` when done.
- Cost guards are deliberate: `min_containers=0`, `max_containers=1`, `scaledown_window=180`.
  Do not "optimize" them without the owner. `modal_app/benchmark.py` and `stress.py` are the
  measurement scripts.
- A cold start (~30 s) is expected and must be waited for. `MODAL__TIMEOUT_SECONDS=180` is the
  budget. Do not reintroduce a short query timeout, a warm-up ping, or a BM25 fallback on cold
  start. Search degrades to BM25-only (`degraded`) only when Modal is unreachable, stopped,
  rejecting, or exceeds the budget. Reranker failure alone returns RRF order marked degraded.
  Degraded results are never cached or confidence-scored.
- Tests set `MODAL__BASE_URL=` so clients raise `ModalUnavailableError`; tests must never call
  Modal.

## Architecture invariants

- One shared `SearchService` (`src/services/search/service.py`) and one source/ingestion
  service behind every interface (REST, Telegram, LangGraph agent, MCP). Never duplicate
  retrieval or ingestion logic in a router or bot.
- PostgreSQL (ParadeDB: pgvector + pg_search, RRF then rerank) is the only store. Do not
  reintroduce a second search engine. Schema changes go through Alembic; the app must not
  create tables at startup. The image is pinned (`paradedb/paradedb:0.27.1-pg18`) and must match
  `compose.yml` and `tests/integration/conftest.py`.
- Embeddings (Qwen3-Embedding-4B, 1024 dims) and reranking run on Modal; the server LLM goes
  through the configurable OpenAI-compatible NVIDIA NIM endpoint. Never mix vectors from
  different embedding models. MCP paths must not call the server LLM.
- Disabled sources never appear in results. Ingestion must keep its safety rules: public
  address check on every hop, robots.txt, approved domain, page text treated as data, not
  instructions.

## Migration state

- OpenSearch, arXiv/PDF, Jina and Ollama code still exists. Remove it only in its scheduled
  phase, only after the replacement works end to end, and only with owner confirmation
  (deleting code or data is irreversible). Ollama is still in `compose.yml`.
- Phase order: 1 DB/search -> 2 Modal -> 3 ingestion -> 4 Telegram -> 5 agent/LLM -> 6 MCP ->
  cross-company balancing -> evaluation/observability -> release checklist. Each phase has a
  gate in `plan.md`; do not start the next phase before the gate passes.
- Work stays on `main` (per `plan.md`), phase by phase. Report at phase completion, and
  immediately on failures or blockers.

## Testing quirks

- `pytest` reads `.env.test` (`env_files` in `pyproject.toml`), `asyncio_mode = auto`.
- `tests/integration/` needs Docker: it starts a throwaway ParadeDB container per session and
  applies Alembic. Without Docker those tests are skipped, not failed.
- Test-first at confirmed seams (red, then minimal green), and mutation-check new modules.
  Fakes replace the network; state explicitly what a fake cannot prove (GPU behavior, live
  provider quality).
- Some legacy suites (Telegram bot, old agent) are expected to fail until Phases 4-5 land.
  Check `tasks.md` before treating a failure as a regression.

## Layout

- API entry: `src/main.py` (lifespan wires services into `app.state`) -> `src/routers/`.
- Config: `src/config.py` (pydantic-settings, `__` nested delimiter; Langfuse uses single
  `LANGFUSE_` names). Real secrets live in gitignored `.env`; `.env.test` is for tests.
- Models/repository: `src/models/knowledge.py`, `src/repositories/knowledge.py`.
- Ingestion: `src/services/ingestion/` (`cli.py`, `jobs.py` worker, `manager.py`, provider
  adapters). Airflow DAG: `airflow/dags/knowledge_ingestion_dag.py`.
- Airflow image is 2.10.3, which pins SQLAlchemy 1.4; the knowledge-base code runs in a separate
  `/opt/knowledge-venv` (see `airflow/Dockerfile`). Do not import app dependencies into the
  Airflow environment or change the pin casually.
- Airflow's metadata lives in its own `airflow_db` database (`airflow/init-db.sql` creates it on a
  fresh volume); sharing `rag_db` broke `airflow db init` because both sides use `alembic_version`.
