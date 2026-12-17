# Tasks: Engineering Knowledge Base

**Input**: `specs/001-engineering-knowledge-base/` (plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md)
**Scope**: remaining work only; completed work is marked `[X]` with evidence. Tests are required (constitution VII): each implementation task is preceded by its test task at a seam agreed with the owner, and ends with a mutation check.

## Format: `- [ ] T### [P?] [US#] Description with file path`
`[P]` = parallelizable. Phases below are the gates from plan.md; a gate task must pass and the owner must confirm before the next phase starts.

---

## Phase 1 (FIXES Phases 1-2): Setup and leftovers (gate: app clean, no OpenSearch, Modal measured)

- [X] T001 Pin ParadeDB image and new volume in `compose.yml` (evidence: `paradedb/paradedb:0.27.1-pg18`, app starts)
- [X] T002 Alembic schema for sources/documents/chunks/jobs in `alembic/versions/0001_knowledge_schema.py` (evidence: integration tests run `alembic upgrade head` on a throwaway container)
- [X] T003 [US1] SearchService with BM25/vector/RRF/rerank/degrade in `src/services/search/service.py` (evidence: `tests/unit/services/test_search_service.py`, 8 pass)
- [X] T004 [US1] Modal client and degradation in `src/services/modal_models/client.py` (evidence: 13 tests, mutation-checked)
- [~] T005 PARTIAL: `tests/integration/test_services.py` rewritten for the new stack and collects (3 pass); `src/services/ollama/prompts.py` comment fixed. Remaining and owned elsewhere: legacy agent/telegram tests (T036, T046), arXiv Airflow DAG and `ArxivSettings` namespace string (T025), README/airflow README (T068)
- [X] T006 NIM health no longer reports healthy without a working key (evidence: `tests/unit/services/test_nim_health.py` 8 tests, 7 mutants caught; root cause: hosted `/models` answers without credentials; now a cached 1-token completion probe, no key = unhealthy. Unverified against the real NIM endpoint)
- [X] T007 Owner step: deploy Modal per `modal_app/README.md`, set `MODAL__BASE_URL`/`MODAL__API_KEY` in `.env` (evidence 2026-12-09: service deployed; live cold start 40.5 s, embed and rerank both returned)
- [X] T008 Run `modal_app/benchmark.py --gpu-hourly 0.99` after 5 idle minutes; record GPU memory fit, cold-start time, latency, cost per 1,000 chunks in `FIXES.md` (SC-010) (evidence 2026-12-09, A10G fp16, both models loaded: GPU peak 15.1 of 22.1 GB; cold start 30.4 s with weights cached; query embed p50 0.97 s; 64 passages 5.6 s; rerank 50 docs 8.8 s; about $0.024 per 1,000 chunks at the assumed $0.99/h; recorded in FIXES.md)
- [X] T009 Verify Qwen3 loading code, reranker yes/no scoring and dependency pins in `modal_app/models_service.py` against the deployed service; fix and re-benchmark if wrong (evidence 2026-12-09: reranker vocabulary projection fixed, GPU lock, batch 4, 1,024-token cap; live stress test 4 concurrent requests, no OOM, peak 20.2/22.1 GB)

**Checkpoint**: app starts; hand-loaded documents searchable; Modal numbers recorded.

---

## Phase 2 (FIXES Phase 3): Ingestion integration and live gates (gate: Cerebras by URL then DeepMind by name, run twice live, no duplicates)

- [X] T010 [US2] Heading chunker `src/services/ingestion/chunker.py` (evidence: 11 tests, 7 mutants caught)
- [X] T011 [US2] SSRF safety `src/services/ingestion/safety.py` and IngestionService `src/services/ingestion/service.py` (evidence: 19 integration tests, 10 mutants caught; fetch-error test added)
- [X] T012 [P] [US2] FallbackFetcher `src/services/ingestion/fetch_chain.py` (evidence: 6 tests, 5 mutants caught)
- [X] T013 [P] [US2] TinyFish, Parallel, Crawl4AI adapters in `src/services/ingestion/{tinyfish,parallel,crawl4ai}.py` (evidence: `test_tinyfish_fetcher.py`, `test_fetch_providers.py`, all mutants caught; fake servers only)
- [X] T014 [US2] DiscoveryService `src/services/ingestion/discovery.py` and search adapters `search_providers.py` (evidence: 13 + 10 tests)
- [X] T015 [US2] Resolver, jobs, worker, manager, factory, CLI (evidence: `test_source_resolver.py`, `test_jobs.py` 13, `test_source_manager.py` 6, `test_ingestion_factory.py` 7)
- [X] T016 [US2] Diagram chunks and LlamaParse adapter (evidence: `test_diagrams.py` 6, `test_llamaparse.py` 5, mutants caught; `Chunk.machine_generated`, `Chunk.is_diagram`, `Chunk.image_url` per data-model.md)
- [X] T017 [US2] Offline Phase 3 flow `tests/integration/test_phase3_flow.py` (add by URL and name, run twice, no duplicates)
- [X] T018 [US2] (evidence: `tests/unit/test_airflow_dag.py`; CLI's imports are covered by `airflow/requirements-knowledge.txt`; Docker image NOT built) Build a virtualenv with project dependencies in `airflow/Dockerfile` and `airflow/requirements-knowledge.txt`; verify minimal dependency list installs and `python -m src.services.ingestion.cli --help` runs in it
- [X] T019 [US2] Image built (`rag-airflow-test:local`) and DAG parsed inside it: `import_errors {}`, tasks `queue_sources/run_jobs/report`, schedule `0 6 * * *`; `/opt/knowledge-venv/bin/python -m src.services.ingestion.cli --help` runs in the image
- [X] T020 [US2] Crawl limits: resolved by design, no code needed (evidence: `IngestionSettings.max_urls_per_source`=200 enforced in `DiscoveryService`, sitemap files capped at 20, robots.txt honoured; we never follow page links, so depth is 0; page fetches are made by the providers, so crawl-delay is theirs. Revisit only if T020a adds Crawl4AI discovery)
- [X] T021 [US2] Provider terms read and recorded in `docs/PROVIDER_TERMS.md`; owner decision 2026-12-07: keep all providers for personal use, accept the risk, revisit before any sale. Remaining unchecked terms (TinyFish, LlamaParse, NIM, Qwen3 licence) are listed there as pre-sale/pre-live actions
- [X] T022 [US2] Owner step: provide `INGESTION__TINYFISH_API_KEY` (and others); run TinyFish fetch/search live against one real page; confirm real field names, `Retry-After` header and extraction quality; adjust `tinyfish.py` and tests (evidence 2026-12-08: TinyFish fetch live OK on cerebras.ai/blog; search resolved 'Google DeepMind' to deepmind.google; Parallel fallback used after a TinyFish SSL timeout. TinyFish/LlamaParse terms still unchecked in docs/PROVIDER_TERMS.md)
- [x] T023 [US2] LlamaParse 10-image test on real architecture diagrams; record whether relationships (not just labels) are explained; verify endpoints in `src/services/ingestion/llamaparse.py`; fall back to a vision model if not
- [X] T020a [US2] Crawl4AI last-resort discovery built: cloud `scan` first (`Crawl4AICloudDiscovery`, rows of URLs), local `POST /crawl` links as fallback (`Crawl4AIDiscovery`); wired as the fourth step in `DiscoveryService` and `make_crawlers`. Fetching also prefers cloud `scrape` (`Crawl4AICloudFetcher`). Tests in `test_discovery.py`, `test_fetch_providers.py`, `test_ingestion_factory.py` (fake servers)
- [X] T020b [US2] (evidence: `tests/integration/test_diagrams.py` 18 pass, mutants caught; decoration filtered before the 10-image budget) Skip logos, icons and banners before describing images (FR-015): test-first in `tests/integration/test_diagrams.py`, implement in `src/services/ingestion/service.py::_describe_images`
- [X] T020c [US2] (evidence: `tests/integration/test_ingestion_service.py` classification cases, 5 mutants caught; address-based) Classify `Document.content_type` (blog/documentation/research) instead of always `blog` (data-model.md Document.content_type): test-first in `tests/integration/test_ingestion_service.py`
- [X] T024 [US2] `list_sources` now returns `active_job` (queued/running) plus status/last_run/last_error; CLI `format_source_row` prints them, covered by unit + real-DB tests
- [X] T025 [US2] arXiv/PDF code removed after owner approval (evidence: 22 tracked files deleted: `src/services/{arxiv,pdf_parser}`, `metadata_fetcher.py`, `repositories/paper.py`, `models/paper.py`, `schemas/{arxiv,pdf_parser}`, `airflow/dags/arxiv_*`, 3 test files; `ArxivSettings`/`PDFParserSettings` removed; `import src.main` ok; suite 215 pass, same 6 known Phase 4/5 failures). Left for later: `arxiv_id`/category field names in agent/Ollama/Gradio code (Phase 5), course notebooks and README (T068)
- [X] T026 [US2] Live gate: add Cerebras by direct URL and Google DeepMind by name, run `work` twice, confirm no duplicate documents (SC-008); record in FIXES.md (evidence 2026-12-08: real ParadeDB 0.27.1; Cerebras by URL and DeepMind by name; re-run enqueue-all + work left 38 docs / 38 distinct URLs / 330 chunks / 330 distinct chunk keys unchanged in shape, +0 duplicates; 15-URL cap used for the gate; image waste found and fixed: nav/footer/poster/ecosystem/small-size filters + per-run description cache)

**Checkpoint (owner confirms before Phase 4)**.

---

## Phase 3: User Story 5 foundations - failure behaviour (cross-cutting, runs alongside Phases 4-6)

- [X] T027 [P] [US5] Test and implement reranker-only failure returns RRF order flagged degraded in `src/services/search/service.py` (tests in `tests/unit/services/test_search_service.py`) (evidence: `test_reranker_failure_keeps_rrf_order_and_marks_degraded`)
- [X] T028 [P] [US5] Database outage test: health reports `unhealthy` with the connection error and overall status `unhealthy` (`tests/api/routers/test_ping.py`)
- [X] T028a [P] [US5] Redis failure and Langfuse outage tests in `tests/api/routers/test_ask.py`; both return 200 with the answer
- [X] T029 [US5] Cache keys carry `KnowledgeRepository.corpus_version()` (sources, enabled count, documents, latest update); changed corpus misses the cache. Tests in `test_ask.py` and `test_source_manager.py`

---

## Phase 4 (FIXES Phase 4): User Story 2 - Telegram source management (Priority P2; gate: list/add/remove/re-enable work, other account refused)

- [X] T030 [US2] Test then implement owner-only guard (single allowed user ID setting) in `src/services/telegram/bot.py` and `src/config.py::TelegramSettings`, before any source-changing handler
- [X] T031 [US2] Run the bot as its own entry point and compose service: `src/services/telegram/run.py`, `compose.yml` (remove polling from API `src/main.py`)
- [X] T032 [P] [US2] `/sources` and "list sources" using `KnowledgeRepository.list_sources` (data-model.md Source.name, Source.domain, Source.enabled, Source.last_run_at, Source.last_error) in `src/services/telegram/commands.py`
- [X] T033 [P] [US2] `/add <url>` via `SourceManager.add_by_url`, `/enable`, `/jobs` (data-model.md Job.status) in `src/services/telegram/commands.py`
- [X] T034 [US2] Add by name with confirmation (`SourceManager.add_by_name`, show site, confirm) and remove = disable with second confirmation for permanent delete (`KnowledgeRepository.set_source_enabled`, `delete_source`)
- [X] T035 [US2] Background ingestion with completion message: worker loop runner `src/services/ingestion/runner.py` and notify callback
- [X] T036 [US2] Rewrite the 4 failing tests in `tests/unit/services/test_telegram.py` for the new bot

---

## Phase 5 (FIXES Phase 5): User Story 3 - Agent and LLM (Priority P3; gate: citations correct, out-of-scope and no-result behave)

- [X] T037 [US3] Align agent factory with caller and honour requested model/result count (`src/services/agents/factory.py`, `src/routers/agentic_ask.py`); test-first in `tests/api/routers/test_agentic_ask.py`
- [X] T038 [P] [US3] Carry retrieved items through agent state so answers return sources (`src/services/agents/state.py`, `nodes/generate_answer_node.py`)
- [X] T039 [P] [US3] Search with the rewrite, answer the original question (`nodes/rewrite_query_node.py`, `nodes/generate_answer_node.py`)
- [X] T040 [P] [US3] Guardrail lets query through when its LLM fails and logs it; rewrite prompts for engineering blogs/docs/research (`nodes/guardrail_node.py`, `src/services/agents/prompts.py`)
- [X] T041 [US3] Grade each chunk by reranker score instead of all-or-nothing (`nodes/grade_documents_node.py`)
- [X] T042 [US3] LangGraph flow: scope check, split up to 4, search via `SearchService`, retry weak sub-questions once, no-good-source answer (`src/services/agents/agentic_rag.py`)
- [X] T043 [US3] Verify and extend existing `trace_id` in `src/routers/agentic_ask.py` and `/feedback`; citations built from stored URLs only (`src/schemas/api/ask.py`, `src/routers/agentic_ask.py`) (FR-028)
- [X] T044 [US3] Configurable OpenAI-compatible endpoint settings in `src/config.py::NVIDIANIMSettings`; remove Ollama service, settings and `src/services/ollama/` once unused (`compose.yml`, `.env.example`)
- [X] T045 [US3] Telegram free-text question path: server LLM down returns sources only (`src/services/telegram/bot.py`)
- [X] T046 [US3] Rewrite the 22 failing agent tests and 2 agentic API tests in `tests/unit/services/agents/` and `tests/api/routers/test_agentic_ask.py`
- [X] T047 [US3] Make blocking search and cache calls non-blocking in async routes (`src/routers/*.py`)
- [X] T048 [US3] Fix Langfuse setting names between `src/config.py` and `.env.example` and add a load test in `tests/unit/test_config.py`

---

## Phase 6 (FIXES Phase 6): User Story 4 - MCP and access control (Priority P4; gate: same question from both tools with citations, reader write refused)

- [X] T049 [US4] Confirm MCP SDK and transport with TinyFish fetch of current docs; update `research.md`
- [X] T050 [US4] `src/auth.py` with `require_reader`/`require_admin`, constant-time compare, 401/403, applied to ask/stream/knowledge/agentic routers; health open. 6 tests in `tests/api/test_auth.py`
- [X] T051 [US4] MCP server in `src/services/mcp/server.py` exposing the five tools from `contracts/mcp-tools.md` on shared `SearchService`/`SourceManager`
- [X] T052 [P] [US4] Search tool accepts up to 4 sub-questions and returns low-confidence flag; tool descriptions guide splitting/rewording (`src/services/mcp/server.py`)
- [X] T053 [P] [US4] Admin tools `add_source`, `disable_source` refused for reader key (`tests/integration/test_mcp_auth.py`)
- [ ] T054 [US4] Verify from Claude Code and OpenCode with a real question; record citations (owner step; deferred)

_Status note (2026-12-17): Phase 1-4 (security, evaluation/accuracy, observability, and offline performance/reliability hardening) are implemented and committed locally only (not pushed), covered by the offline gate (549 passed, ruff/mypy clean in 120 source files). Phase 4 adds the bounded 300 s agentic deadline with per-node/request metrics and sources-only degraded fallback, per-process Modal admission/backpressure (`MODAL__MAX_CONCURRENT_REQUESTS=2`, `MODAL__QUEUE_TIMEOUT_SECONDS=5`) with busy fail-fast BM25 without cooldown, removal of forced `LANGFUSE_DEBUG=true`, and Airflow configured-admin sync plus legacy `admin` cleanup. Live paid evaluation/deploy/benchmark runs, pushing local commits, T054, and live-evidence decisions (rerank max_length/pool, warm-GPU policy, cache TTL, dynamic batching) remain owner-gated._

---

## Phase 7: User Story 1/3 - Cross-company balancing (section 5)

- [X] T055 [US1] Test-first balancing in `src/services/search/balance.py`: dedupe, min 2 per sub-question where relevant, max 3 per company (lifted when a company is named), 12 total, never pad; settings in `src/config.py::VectorSearchSettings`
- [X] T056 [US3] Wire balancing into `SearchService.search` and the agent answer format (approaches by company, trade-offs, labelled suggestions, gaps) in `src/services/agents/nodes/generate_answer_node.py`
- [X] T057 [US1] Gate: broad question over at least 3 indexed companies returns 3+ companies without naming any (SC-005), test in `tests/integration/test_balancing.py`

---

## Phase 8: User Story 6 - Evaluation and observability (section 7)

- [X] T058 [US6] Evaluation task format and 20-50 seed tasks from real failures in `tests/eval/tasks.yaml`
- [X] T059 [US6] Code-based runner (recall@50, nDCG@8, citation validity, tool/source action) in `src/services/evaluation/runner.py`; separate regression and capability sets
- [X] T060 [P] [US6] Ragas judge for faithfulness/relevance only, using the server LLM, with spot-check notes in `src/services/evaluation/judge.py`
- [X] T061 [P] [US6] Trace every step with latency, errors, tokens, model/prompt versions and Modal cost; scrub secrets (`src/services/langfuse/`, `src/services/ingestion/jobs.py`)
- [X] T062 [US6] Reuse existing `/feedback` route in `src/routers/agentic_ask.py`; Telegram thumbs feedback storing trace ID and rating; failures appended to evaluation set (new Feedback entity in `src/models/knowledge.py` plus Alembic migration `0002`)
- [X] T063 [US6] Run offline evaluation before any later model/chunking/prompt change (SC-009)

---

## Phase 9: Polish and release checklist (section 8)

- [X] T064 Redis-backed fixed-window rate limit (`RateLimitMiddleware` + `RedisRateLimiter`), keyed by API key or client address, health/docs exempt, fail-open on Redis outage; 4 tests in `tests/api/test_rate_limit.py`
- [X] T065 Change default passwords; remove published database and cache ports from `compose.yml`; verify with `docker compose ps`
- [X] T066 Airflow dependency compatibility verified in the built image: Airflow 2.10.3 env parses the DAG (SQLAlchemy 1.4) while the shared code runs in `/opt/knowledge-venv` (SQLAlchemy 2.1); CLI starts
- [X] T067 Backup and restore test of the ParadeDB volume; document in `README.md` (verified 2026-12-15: `pg_dump` of the 2-source corpus restored into a fresh pinned ParadeDB container: 2 sources / 39 documents / 166 chunks, `alembic_version` `0002_feedback`, BM25 query returns hits; procedure in README "Backup and restore")
- [X] T068 Full add -> index -> ask -> remove cycle live; run entire test suite (`uv run pytest`) all green; update `README.md` and `CLAUDE.md` for the new architecture (verified 2026-12-15: MCP admin `add_source` queued `example.com`, CLI `work` indexed 4 documents with real Modal embeddings while 2 dead links failed on their own, `POST /api/v1/ask` returned a grounded answer citing stored URLs with `search_mode=hybrid degraded=False`, `delete_source` cascaded back to 2 sources / 39 documents / 166 chunks; Modal stopped afterwards. Suite 453 passed, ruff and mypy clean)

---

## Phase 10: Verified optimisations and evaluation reliability (2026-12-16)

- [X] T069 [US6] Raise the NVIDIA NIM timeout default to 300 s in `src/config.py` and `.env.example`; config test (R014) (evidence: `test_nim_answer_timeout_defaults_to_five_minutes`; `.env.example` sets `NVIDIA_NIM__TIMEOUT_SECONDS=300`)
- [X] T070 [US6] Shared non-degraded low-confidence no-answer rule in `src/services/search/service.py`; use it in `/ask`, `/stream`, Telegram free text and `evaluation/cli.py::ask_task`; regression tests keep degraded BM25 answers (R009) (evidence: `is_low_confidence_no_answer`, `NO_RELIABLE_ANSWER_TEXT`; API `/ask` + `/stream`, Telegram, eval `ask_task` and degraded-answer tests; `test_low_confidence_no_answer_rule_only_refuses_non_degraded_low`)
- [X] T071 [US6] `NO_ANSWER` sentinel in `GENERATE_ANSWER_PROMPT`; `generate_answer_node` returns `NO_GOOD_SOURCE` with no sources; prompt version bumped (C005) (evidence: `NO_ANSWER_SENTINEL`, `_is_no_answer`, `generate-answer-v2`; parametrized sentinel tests assert `relevant_sources=[]`)
- [X] T072 [US6] Guardrail prompt names sports/trivia and other out-of-scope categories; version bumped; failure-open kept (C006) (evidence: `guardrail-v2` names sports/World Cup/trivia/news/cooking/etc.; prompt hardening test and existing failure-open test pass)
- [X] T073 [US6] Split prompt always splits comparisons/trade-offs/both-X-and-Y questions; version bumped (C003) (evidence: `split-questions-v2`; prompt hardening test asserts comparison/trade-off/both-X-and-Y rules)
- [X] T074 [US1] Exact-match Redis query-embedding cache keyed by model + query-prompt version + query text, TTL, failure-safe; wired into API, MCP, Telegram and evaluation (optimisation #7) (evidence: `src/services/cache/query_embeddings.py`, `make_query_embedding_cache` in `cache/factory.py`, `EmbeddingsClientWrapper.embed_query/embed_queries`; 11 tests in `test_query_embedding_cache.py` cover key separation, TTL, failure-not-cached, Redis/malformed misses and batch misses)
- [X] T075 [US1] Batch sub-question embeddings and rerank groups: `EmbeddingsClientWrapper.embed_queries`, `ModalModelsClient.rerank_batch`, Modal `/rerank` batch shape, `SearchService` multi-query path; fake-server and search tests (optimisation #1) (evidence: `rerank_batch` chunks >8 groups and falls back for >100 docs; batch endpoint shape in `modal_app/models_service.py`; `test_modal_client.py` 24 passed; `test_search_service.py` batch embed/rerank, degraded fallback and empty-group tests; balancing integration test passes)
- [X] T076 [US1] Keep `RERANK_MAX_LENGTH=1024`; bounded benchmark-only `RERANKER__MAX_LENGTH` request override and benchmark output for latency/ranking overlap (optimisation #5, apply only on no loss) (evidence: default 1024 unchanged; config validator 128..1024 tested; reranker client/factory forwards `max_length`; `modal_app/benchmark.py --rerank-lengths` reports latency + top-5 overlap; no lower cap applied; live A/B under T080)
- [X] T077 [US1] Owner-gated #2 memory-snapshot benchmark: compare CPU snapshot cold start with the current ~30 s; enable only if stable and faster (evidence 2026-12-16: production baseline cold start 28.7 s; throwaway CPU-snapshot app first snapshot creation 45.0 s, restores 16.7 s and 6.8 s, then a second snapshot creation stalled after checkpoint shard loading with request timeout >600 s; not stable, not enabled; scratch app stopped 0 tasks)
- [X] T078 [US1] Owner-gated #3 concurrency check with `modal_app/stress.py`; add dynamic batching only if real bursts are measured (evidence 2026-12-16: 50 longest real chunks, longest 4,584 chars; 4 concurrent rerank + 2 concurrent embed all HTTP 200; rerank 70.8-81.0 s, embed 50.0-82.0 s; GPU peak 20.22/22.08 GB; PASS; no dynamic batching added)
- [X] T079 [US6] Offline gate: focused tests, full `uv run pytest`, `uv run ruff check --fix`, `uv run mypy src/`; update `FIXES.md` and this task list with evidence (evidence 2026-12-16: focused 135 passed; full suite 490 passed; ruff clean; mypy clean in 116 source files (ignore_errors=true); modal files compile; `git diff --check` clean; `FIXES.md` Phase 10 section added)
- [X] T080 [US6] Owner-confirmed live gate: deploy updated Modal service, run R009/C003/C005/C006/R014 repeatedly, then #1 warm latency and #5 rerank-length A/B; record in `FIXES.md`; `make modal-down` (evidence 2026-12-16: updated service deployed; eval run passed R014/C003/C005/C006 but failed R009 because rerank scored 0.892 on the Cerebras blog listing chunk containing neither France nor capital, leaving confidence ok; benchmark cold start 28.7 s, query embed p50 599 ms, rerank 50 docs mean 3.93 s, 512 vs 1024 overlap 1.00; default 1024 kept. 2026-12-17 fixes: `ef10258` preserves rerank suffix when truncating long documents; direct R009 search now scores 0.0008199 with confidence low; `b238921` removes tiny NIM per-node max_tokens caps so guardrail/split/rewrite use configured 4096 budget, fixing C003 multi-company split. Two sequential post-fix live runs passed 5/5 each; final offline gate 493 passed, ruff/mypy clean; all apps stopped via `make modal-down`, `knowledge-models` Tasks 0)

---

## Dependencies and order

- Phase 1 (T005-T009) before live Phase 2 tasks needing embeddings (T022-T026).
- T018-T019 independent of T022-T023; T025 only after T017 and T022 pass and the owner confirms.
- Phase 4 needs T015 (SourceManager, built). Phase 5 needs T003 (built) and T044 for the endpoint. Phase 6 needs T050 before T051. T055 before T056.
- Parallel: T012/T013 done; T027/T028; T032/T033; T038-T040; T052/T053; T060/T061.

## Implementation strategy

MVP is User Story 1 + 2: Phases 1-2 (search plus ingestion working live). Then Telegram (Phase 4), agent (5), MCP (6). Report to the owner at the end of each gate and wait for confirmation before the next.
