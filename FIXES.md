# Engineering knowledge base: implementation plan

Base: this engineering knowledge base with OpenSearch removed. Checked against the current codebase: skip what you have already done. Nothing here has been built or run.

## 1. Decisions

| Area | Choice |
|---|---|
|Storage and search|PostgreSQL: pgvector + pg_search (BM25), merged with RRF|
|Embedding|Qwen3-Embedding-4B, 1024 dimensions, on Modal|
|Reranker|Qwen3-Reranker-4B, on Modal|
|Sources|Added manually, through Telegram, refreshed by Airflow|
|Fetching|Feeds and sitemaps first. Search: TinyFish, then Exa. Extraction: TinyFish, then Parallel, then Crawl4AI (cloud first, local container fallback)|
|Diagrams|LlamaParse, only after a 10-image test|
|Access|Reader and admin keys|
|Search scope|All enabled sources unless one is named|
|CLI tools|MCP; the tool's own model rewrites and answers|
|Server LLM|One configurable OpenAI-compatible endpoint|
|Kept|Redis, Telegram, Airflow, LangGraph, Langfuse, FastAPI|
|Skipped for now|X, Executor|

## 2. Architecture

- **Ingestion:** source or URL -> discover -> job -> ingestion worker: fetch -> clean -> describe diagrams -> chunk -> embed -> PostgreSQL.
- **Search (shared by all interfaces):** one or more queries -> per query: BM25 + vector -> RRF (top 50) -> rerank -> balance -> results with URLs (section 5).
- **CLI tools:** MCP -> shared search -> the tool's model answers.
- **Telegram and agentic API:** LangGraph -> shared search -> server LLM answers.

One search service and one source service sit behind every interface, so behaviour does not drift.

## 3. Fix existing problems first

| Problem | Fix |
|---|---|
|Agentic endpoint fails on a mismatched `model` argument|Align the factory with its caller; honour the requested model and result count|
|Chunker crashes on documents under 100 words|Correct the short-document path|
|Chunker inserts literal `\n` text|Join sections with real line breaks|
|Agentic answers return no sources|Carry retrieved items through the agent state|
|Answer targets the rewritten query|Search with the rewrite, answer the original question|
|Guardrail rejects valid queries when its LLM fails|Let the query through and log the failure|
|Guardrail and prompts are arXiv-only|Rewrite for engineering blogs, docs and research|
|Grading passes or fails all chunks together|Filter each chunk by reranker score|
|Langfuse setting names differ between config and example file|Use one naming form and check it loads|
|Blocking search and cache calls in async routes|Make them non-blocking|
|Telegram polling inside a multi-worker API|Run the bot as its own service|

## 4. Phases

Finish each phase and pass its check before starting the next.

### Phase 1: database and search
- Switch to a pinned ParadeDB image on a new volume. Back up existing data first.
- Use versioned migrations.
- Tables: **sources** (name, domain, feed URL, enabled, status, last run), **documents** (source, URL, title, date, content hash), **chunks** (text, heading, embedding; for diagrams, image URL and machine-generated flag), **jobs** (type, status, error).
- Replace every remaining OpenSearch reference, including health check, Airflow, Telegram, settings and tests.
- Build the shared search service. Disabled sources never appear in results.
- **Check:** the app starts cleanly; a few hand-loaded documents are searchable.

### Phase 2: Modal models
- One service on an A10 GPU with separate embed and rerank operations, protected by authentication.
- Cache model weights, scale to zero when idle, cap at one container, set a spend limit.
- Send embeddings in batches. Allow a long enough timeout for cold starts.
- If Modal is unavailable: search uses BM25 only and says so; ingestion waits and retries. Never mix vectors from different models.
- Free credits are $30 a month. A10 is about $0.99 an hour, so under 30 GPU hours.
- **Check:** both models fit in memory; record cold-start time, latency and cost per 1,000 chunks.

### Phase 3: ingestion and sources
**Discovery order**
1. RSS or Atom feed.
2. Sitemap.
3. TinyFish Search, limited to the source's domain (free: 30 requests a minute).
4. Exa, if TinyFish Search fails or misses content ($10 free a month).
5. Crawl4AI, only for sites where the others miss content.

**Fetching**
- TinyFish Fetch: up to 10 URLs per request, 150 URLs a minute free.
- Parallel Extract is the fallback when TinyFish fails ($5 free a month, card required, about $1 per 1,000 URLs).
- Check Exa and Parallel storage terms before saving their content. Add each fallback only when a real site needs it. Brave is excluded: its terms bar storing results.
- Crawl4AI runs on its cloud plan first (`tools/scrape` for one page, `tools/scan` for a site's URLs) and falls back to the self-hosted Apache 2.0 container when no cloud key is set or the cloud call fails. No per-page fee locally; the cloud free plan is limited to 2 concurrent calls. This choice relies on a comparison published by ScrapeGraphAI, a competing vendor.

**Three ways in**

| Method | Flow |
|---|---|
|Telegram, by name|Agent finds the official site -> shows it -> you confirm -> discovers and indexes|
|Direct URL|Fetch and index that page; no LLM. Filed under a built-in 'manual' source if it matches none|
|Airflow schedule|Check enabled sources -> index only new or changed pages|

- Replace the arXiv workflow with: load sources -> discover -> fetch -> index -> report. Keep a daily schedule.
- Manual and scheduled runs create jobs; a separate ingestion worker runs them, using one ingestion service.
- Skip unchanged content; avoid duplicate URLs; one failing source must not stop the others.
- Allow only one active run per source.
- Chunk by headings, about 300-500 tokens, with title and heading attached.
- Safety: respect robots.txt and site terms; stay on the approved domain; limit pages and depth; refuse private or internal network addresses; treat page text as data, never as instructions.

**Diagrams (LlamaParse)**
- First test 10 real architecture diagrams. Proceed only if it explains relationships, not just labels; otherwise try a vision model.
- Skip logos, icons and banners. Process each image once.
- Store each description as a chunk linked to the article and image URL, marked as machine-generated.
- Free: 10,000 credits a month; Agentic tier is 10 credits an image (about 1,000 images).
- If it fails, index the text anyway.

- Remove arXiv and PDF code only after the replacement works. Keep PDF parsing if you want research PDFs.
- **Check:** add Cerebras by direct URL, then Google DeepMind by name; run twice and confirm no duplicates.

### Phase 4: Telegram
- Restrict the bot to your own user ID. Do this before enabling source changes.
- List sources with `/sources` or "list sources": name, domain, enabled state, document count, last run, last error.
- Commands without an LLM: list sources, add URL, remove, enable, show job status.
- Free text such as "add Google DeepMind" uses the LLM only to pick the action and source.
- Adding by name needs confirmation. Remove disables by default; permanent deletion asks again.
- Long ingestions run in the background and report when done.
- **Check:** list, add, remove and re-enable work; another account is refused.

### Phase 5: agent and LLM
- Replace the Ollama-only client with the configurable endpoint. Remove the Ollama service once nothing uses it.
- Candidate free tiers: Gemini, Groq, OpenRouter. Their limits are not yet checked.
- LangGraph flow: scope check -> split if broad -> search -> retry weak sub-questions -> answer.
- Engineering design and brainstorming questions are in scope.
- Up to 4 sub-questions, each retried at most once. If all stay weak, say no good source was found.
- Cite only retrieved documents; build the links from stored URLs.
- **Check:** answers carry correct citations; out-of-scope and no-result cases behave.

### Phase 6: MCP for Claude Code and OpenCode
- Tools: search documents, get a document, list sources, add source or URL, disable source.
- Search accepts up to 4 sub-questions in one call; the tool description tells the client model when to split.
- Search returns text, title, URL, rerank score and a low-confidence flag.
- The tool description asks the client model to reword weak sub-questions and search once more. This is guidance, not a guarantee.
- No server LLM on this path.
- **Reader key:** search, read, list sources. **Admin key:** also add and disable. The server enforces this on MCP and the API; a missing or wrong key is refused.
- Re-enable, permanent delete and job status stay in Telegram.
- Admin write tools still require your approval.
- Tune the low-confidence threshold on your evaluation set.
- **Check:** the same question works from both tools with citations.

## 5. Cross-company brainstorming search

Example: "How can I build a knowledge base and solve scalability and latency issues?"

1. Search all enabled sources unless one is named.
2. Keep simple questions as one query; split broad ones into up to 4 sub-questions (coding tool's model or LangGraph).
3. Send them in one search call.
4. For each: hybrid search -> RRF -> rerank.
5. After reranking, remove duplicates; keep at least 2 results per sub-question where relevant ones exist; at most 3 per company; up to 12 in total. Never pad with weak results. Lift the company cap when one company is named.
6. Retry only weak sub-questions, once each.
7. Answer with approaches by company, citations and trade-offs, then suggestions for your project, labelled as suggestions.
8. State gaps and suggest sources to add; do not add them automatically.

The numbers are starting values to tune. Four sub-questions can mean four times the reranking, before retries.

**Check:** a broad question returns relevant results from several indexed companies without naming any.

## 6. When things fail

| Failure | Behaviour |
|---|---|
|Modal cold|Search waits for the container (about 30 s) and returns the full answer|
|Modal down (unreachable, stopped, rejecting, or no answer within 180 s)|Search uses BM25 only, marked degraded; ingestion retries later|
|Reranker alone fails|Return RRF order, marked degraded|
|Degraded search|No score check or retry; confidence reported as unknown|
|Server LLM down|Telegram returns sources without an answer; slash commands and MCP search still work|
|Redis down|Skip cache|
|Fetch or search provider fails|Back off, then use the next fallback|
|LlamaParse fails|Index text only|
|Langfuse down|Continue without traces|
|PostgreSQL down|Stop search and ingestion; report unhealthy|

## 7. Evaluation and observability

### Evaluation
- Start with 20-50 tasks from real failures; grow to 50-100.
- Cover: normal questions, exact terms, multi-source, no-answer, out-of-scope, source add and remove, reader key refused on writes.
- Brainstorm tasks: check sub-question coverage, company spread, relevance and citations.
- Code-based checks first: recall@50, nDCG@8, citation validity, correct tool and source action.
- LLM judge (Ragas, using the server LLM) only for faithfulness and relevance. Spot-check it against your own ratings.
- Keep regression tests (should always pass) separate from harder capability tests.
- Run offline before changing models, chunking or prompts. Repeat agent tests several times.
- Sample live answers for checks after release.

### Offline evaluation baseline (2026-12-13, live Modal + NVIDIA NIM, 2 sources / 39 documents)

Command: `uv run python -m src.services.evaluation.cli` with `POSTGRES_DATABASE_URL` pointed at
`127.0.0.1:5432` (the DB was still published then), top-k 8, no Ragas judge. Result: 17 passed,
4 failed, 5 skipped (2 capability tasks need 3 sources, 2 are mutating, C012 needs 3 sources).
Since T065 the host port is gone; rerun inside the compose network:

```bash
docker compose run --rm -v "$PWD:/work" -w /work api python -m src.services.evaluation.cli
```

| Task | Result | Meaning |
|---|---|---|
| R009 (ask, out-of-domain) | failed: answered "grounded" | `/ask` has no scope check; only the agent declines out-of-scope questions |
| C005 (agentic, no stored answer) | failed: answered "grounded" | Loose reranked hits still pass grading, so the agent does not state the gap |
| C003 (agentic, multi-source) | flaky (failed, then passed on rerun) | Trade-off answer sometimes cites one company only |
| C006 (agentic, sports) | flaky (passed, then answered "no_answer") | Scope verdict varies for clearly out-of-domain questions |

Seed-task corrections the baseline forced: R008 now uses two sub-questions and only asserts the
total cap (naming a company lifts its per-company cap by design); R012 asserts the refusal, not
HTTP 403 (MCP carries `ToolError` inside HTTP 200); C010 allows the documented 4 x 5 MCP
per-sub-question shape. The runner now grades each URL once in nDCG (several chunks per document
used to push nDCG above 1.0).

NIM timeout note: with the default 120 s, R014 timed out twice; the same question completed in
107 s when the timeout was raised to 300 s. The 120 s default is marginal for the reasoning model.

### Observability
- Langfuse, with OpenTelemetry GenAI naming (still under development).
- Trace each step: search, rerank, LLM, tool call, ingestion job.
- Record latency, errors, timeouts, tokens, model and prompt versions, Modal cost.
- Collect thumbs up or down in Telegram; add failures to the evaluation set.
- Keep secrets out of traces.
- Through MCP you can trace retrieval, not the client's final answer.

Implemented (2026-12-17, committed locally only; not pushed):
- MCP tool spans (`mcp.<tool>`) with scrubbed inputs, result summaries, latency, error level
  and status message; MCP `/metrics` and `/health` routes.
- Request IDs (`X-Request-ID` accepted only when safe, otherwise generated), pure-ASGI
  request-context middleware so IDs survive streaming responses, and JSON logs scrubbed with
  the Langfuse scrubber.
- Prometheus metrics on `GET /metrics` (API and MCP), using bounded labels only: HTTP
  requests/duration, 429s, search outcomes/duration, Modal failures/duration/in-flight/
  queue-wait/backpressure rejections, NIM generation outcomes/duration/empties/retries, cache
  lookups, agentic request and per-node durations, sources-only fallbacks and deadline
  expirations, MCP tool calls/duration and ingestion jobs/pages.
- Agentic end-to-end request budget: `AGENTIC__TIMEOUT_SECONDS=300`; once the monotonic
  deadline expires, guardrail/split/search/rewrite/generate nodes skip further work and
  return a sources-only fallback with `degraded` and `answer_generation_failed` set (the
  internal state/trace records `budget_exhausted`); `rag_agentic_request_duration_seconds`,
  `rag_agentic_node_duration_seconds{node}` and `rag_agentic_deadline_exceeded_total` track
  the path.
- Modal app-level admission/backpressure: per-process `BoundedSemaphore` with
  `MODAL__MAX_CONCURRENT_REQUESTS=2` and `MODAL__QUEUE_TIMEOUT_SECONDS=5`; a request that
  cannot get a slot raises `ModalBusyError` (subclass of `ModalUnavailableError`), degrades
  only the current search to BM25 and does not start the 30 s Modal cooldown. Metrics:
  `rag_modal_requests_in_flight`, `rag_modal_queue_wait_seconds{operation}`,
  `rag_modal_backpressure_rejections_total{operation}` and
  `rag_modal_failures_total{operation,reason="busy"}`.
- Hygiene: `compose.yml` no longer forces `LANGFUSE_DEBUG=true`; `airflow/entrypoint.sh`
  creates the configured administrative account or resets its password and deletes any
  legacy `admin` user.
- Suggested alerts: sustained degraded-search share, a rising
  `rag_agentic_answer_generation_failed_total` or `rag_agentic_deadline_exceeded_total`,
  repeated `rag_modal_backpressure_rejections_total` or `rag_nim_empty_responses_total`
  (especially `finish_reason="length"`), 429 spikes, cache error spikes and failed ingestion
  jobs. Modal has no health probe by design; infer its health from degraded search and Modal
  failure/busy metrics.
- Evaluation trend practice: keep writing `--report` outputs from live runs and compare pass
  rate, recall@50, nDCG@8, skipped tasks and judge faithfulness across runs; failed answers
  remain candidates for `tests/eval/tasks.yaml --append`.
- Evaluation trend practice: keep writing `--report` outputs from live runs and compare pass
  rate, recall@50, nDCG@8, skipped tasks and judge faithfulness across runs; failed answers
  remain candidates for `tests/eval/tasks.yaml --append`.

## 8. Before calling it done
- API authentication and rate limits.
- Change default passwords; do not expose database or cache ports.
- Clear or version cached answers when sources change.
- Return the trace ID with agentic answers so feedback works.
- Check Airflow dependencies are compatible with the shared code.
- Test database backup and restore.
- Run all tests and one full add -> index -> ask -> remove cycle.

Release checklist status (2026-12-15): T064-T068 are done (rate limit; rotated password and
unpublished DB/cache ports; Airflow compatibility plus its own `airflow_db`; backup/restore
verified by restoring a live dump into a fresh pinned container; live add -> index -> ask ->
remove cycle with real Modal and NIM, suite 453 passed). README.md is rewritten for the new
architecture. Still open: T054 (real Claude Code + OpenCode question check, owner step) and the
eval gaps recorded in the baseline table above (ask scope check, agentic no-answer, flaky agentic
scope/trade-off).

## Modal benchmark (2026-12-09, A10G, fp16, both Qwen3-4B models loaded)

| Measure | Result |
|---|---|
| Cold start (weights already on the volume) | 30.4 s (first ever deploy took about 137 s while downloading weights) |
| GPU memory peak | 15.1 GB of 22.1 GB usable: fits with about 7 GB spare. A T4 (16 GB) would not. |
| Query embedding | p50 0.97 s, p95 4.4 s |
| Embedding 64 passages | 5.6 s mean (87 ms per chunk) |
| Reranking 50 documents | 8.8 s mean (the slow part) |
| Cost to embed 1,000 chunks | about $0.024 GPU time (at the assumed $0.99/h; Modal's real A10G price not verified) |
| Idle tail | now 180 s (was 300 s): about $0.05 per cold start instead of $0.082 (at the assumed $0.99/h) |

Conclusion: memory and cost are fine on A10G fp16, so 8-bit or an L4 is not needed for either. The real problem is rerank latency. Cost control: scaledown_window 180 s, min_containers 0, `make modal-down` when not in use.

## Rerank pool 50 -> 20 (2026-12-10, live corpus: 39 documents, 166 chunks, A10G)

15 real questions across both sources, production `SearchService`, same reranker; cold start 30.2 s, nothing degraded.

| Measure | Pool 50 | Pool 20 |
|---|---|---|
| Identical top-1 / top-3 / top-5 | - | 15/15, 15/15, 15/15 |
| Mean top-8 overlap | - | 7.2 of 8 |
| Warm search, mean / p50 | 6.6 s / 6.3 s | 3.6 s / 3.3 s |
| Hits only pool 50 can return (RRF rank 21-50) | 9 (tail positions 6-8 only) | - |

The 9 extra items were all at ranks 6-8; mean top-8 rerank score was +0.05 higher for pool 50, with one material case (+0.24 on the cost question). The answer-bearing top-5 never changed, and the API default is `top_k=3`. No labeled evaluation set exists yet (Phase 8), so this measures stability and rerank-score tails, not true relevance. Decision: keep 20.

## Verified optimisations and evaluation reliability (2026-12-16)

Plan: `specs/001-engineering-knowledge-base/plan.md` Phase 10 (T069-T080). Owner decisions:
drop optimisation #4 (attention/kernel tuning); keep the rerank cap at 1024 until a live A/B
proves no quality loss; make #7 an exact-match query-embedding cache only; use Langfuse Cloud
as the sole observability/dashboard/evaluation surface.

Implemented offline:

- **R009** - shared `is_low_confidence_no_answer` rule in `src/services/search/service.py`
  returns a no-reliable-answer response with no citations and no LLM call for non-degraded
  hybrid results whose best rerank score is below the threshold. Wired into `/ask`, `/stream`,
  Telegram free text and the evaluation `ask_task`. Degraded BM25 results still answer with
  the keyword-only notice.
- **C005** - `GENERATE_ANSWER_PROMPT` returns the `NO_ANSWER` sentinel when excerpts do not
  answer; `generate_answer_node` maps it to `NO_GOOD_SOURCE` with empty `relevant_sources`.
  Prompt version bumped to `generate-answer-v2`.
- **C003 / C006** - `split-questions-v2` always splits comparisons, trade-offs and "both X and
  Y" questions; `guardrail-v2` names sports, the World Cup, teams, players, trivia, news,
  cooking, entertainment, personal advice, history, medicine and pure math as out of scope.
  Guardrail failure-open behaviour is unchanged.
- **R014** - `NVIDIA_NIM__TIMEOUT_SECONDS` default raised from 120 to 300 s in `src/config.py`
  and `.env.example`.
- **#7 query-embedding cache** - `src/services/cache/query_embeddings.py` keys exact queries by
  embedding model, query-prompt version (`embed-query-v1`) and query text; TTL comes from
  `REDIS__TTL_HOURS`; failed embedding calls are never stored and Redis/JSON errors are misses.
  Wired into API, MCP, Telegram and evaluation through the embeddings factory.
- **#1 batched sub-question work** - `EmbeddingsClientWrapper.embed_queries` embeds all missing
  sub-question queries in one model call; `ModalModelsClient.rerank_batch` sends up to 8
  query-document groups per `/rerank` request (chunking above that and falling back to
  per-query requests when a group exceeds 100 documents); `SearchService` uses the batch path
  for multi-query searches while preserving balancing, confidence, degradation and cost.
  The Modal `/rerank` endpoint accepts both the original single-query shape and the new
  `queries` list; batch responses are one score list per group in request order.
- **#5 rerank length profile** - service default stays `RERANK_MAX_LENGTH=1024`. Optional
  request/setting `RERANKER__MAX_LENGTH` is validated to 128..1024 (service default when
  unset); `modal_app/benchmark.py --rerank-lengths 1024,512` reports mean latency and top-5
  overlap against the first length. No lower cap is adopted until the live A/B and evaluation
  show no quality loss.
- **#2 memory snapshots / #3 dynamic batching** - no code changes. Benchmarked live on
  2026-12-16 (T077, T078): snapshots were not stable (second snapshot creation stalled), so
  not enabled; concurrency stress passed with no OOM and no evidence of request bursts, so
  dynamic batching was not added.

Offline proof (2026-12-16): focused suites 135 passed; full `uv run pytest` 490 passed
(Pydantic/SQLAlchemy deprecation warnings only); `uv run ruff check --fix` clean;
`uv run mypy src/` clean in 116 source files (mypy has `ignore_errors=true`); both Modal files
compile; `git diff --check` clean.

Live evidence (2026-12-16, owner-approved; deployed `knowledge-models` and stopped all apps
with `make modal-down`, `Tasks 0` on both apps):

- **T078 concurrency check - PASS.** `docker compose run --rm -v "$PWD:/work" -w /work api
  env PYTHONPATH=. python modal_app/stress.py`: 50 longest real chunks (longest 4,584 chars),
  4 concurrent `/rerank` + 2 concurrent `/embed` requests; all returned 200; rerank
  70.8-81.0 s, embed 50.0-82.0 s; GPU peak 20.22 of 22.08 GB. No OOM, no dynamic batching
  needed.
- **T077 CPU memory-snapshot benchmark - not enabled.** Production baseline cold start
  28.7 s. A throwaway `knowledge-models-snapshot-bench` app loading both models on CPU in
  `@modal.enter(snap=True)` and moving them to CUDA after restore recorded: first
  invocation/snapshot creation 45.0 s, restores 16.7 s and 6.8 s, then a second snapshot
  creation stalled after loading checkpoint shards (about 20 s per shard; request timed out
  after 600 s). Not stable enough to enable; scratch app stopped (0 tasks).
- **T080 live gate - FAILED on R009; remains open.** Updated Modal service deployed (3.858 s).
  Captured eval run for R009/C003/C005/C006/R014 passed 4/5: R014, C003, C005, C006 passed;
  R009 failed (`answer kind 'grounded' != 'no_answer'`). Diagnosis: live search returned an
  `ok` confidence with rerank score `0.892` for a 4,584-char Cerebras blog-listing chunk that
  contains neither `France` nor `capital`; the shared low-confidence rule therefore did not
  fire. Two direct search calls reproduced the same top score. NIM reasoning-model warnings
  (`finish_reason='length'` at max_tokens 200/300/120) appeared on guardrail/split/rewrite
  calls; C003 and C005 still passed, C006's guardrail scored 0 on a successful call. Because
  R009 fails deterministically, the repetition gate is not met and no feature change was made.
- **T080 #1 warm latency and #5 rerank A/B** (`modal_app/benchmark.py --gpu-hourly 0.99
  --rerank-lengths 1024,512`, production service cold): cold start 28.7 s; GPU peak 15.1 of
  22.08 GB; query embed p50 599 ms, p95 619 ms; rerank 50 docs mean 3.93 s;
  `max_length=1024` mean 4.30 s, `max_length=512` mean 3.97 s, top-5 overlap 1.00 against
  1024; embed 64 passages mean 4.78 s (75 ms/chunk); GPU cost $0.0206 per 1,000 chunks.
  Keep deployed default `RERANK_MAX_LENGTH=1024`; the live eval gate did not pass and only
  the 50-document A/B overlap was measured.

Post-fix live gate (2026-12-17, owner-approved; updated `knowledge-models` deployed and then
stopped via `make modal-down`; `modal app list` shows `Tasks 0`):

- **R009 rerank suffix fix (`ef10258`).** Root cause: `modal_app/models_service.py`
  tokenized the whole rerank string with `truncation=True, max_length=RERANK_MAX_LENGTH`.
  A long chunk (the 4,584-char Cerebras blog listing) lost the assistant suffix and got a
  meaningless score (`0.892`). `_build_rerank_inputs` now truncates only the document body
  to `max_length - len(prefix) - len(suffix)` and always preserves the suffix; regression
  tests are in `tests/unit/test_rerank_tokenization.py`. Live direct search after deploy:
  `confidence: "low"`, top score `0.0008199`, degraded false; R009 passes as no-answer.
- **C003 NIM budget fix (`b238921`).** Root cause: hardcoded per-node `max_tokens` caps
  (guardrail 200, split 300, rewrite 120) truncated the reasoning model to empty content,
  forcing fallback to one query and one company. Removed the caps so the configured NIM
  client budget (4096) is used; regression test added in
  `tests/unit/services/agents/test_nodes.py`. Subsequent runs split C003 into 4
  sub-questions and passed the multi-source check.
- **Live repeated evaluation gate - PASS.** Two sequential runs of
  R009/C003/C005/C006/R014 both passed 5/5 (reports
  `/tmp/opencode/t080-eval-fixed-run3.json`, `/tmp/opencode/t080-eval-fixed-run4.json`;
  logs `...run3.log`, `...run4.log`). Run4 C003 logged a generation failure and fell back
  to a sources-only answer but still passed. Final offline gate after fixes: `uv run pytest`
  493 passed, `ruff check` clean, `mypy src/` clean in 116 source files; `git diff --check`
  clean.

Phase 4 offline hardening status (2026-12-17, committed locally only; not pushed):
agentic end-to-end deadline (`AGENTIC__TIMEOUT_SECONDS=300`) with node/request metrics and
degraded sources-only fallback, Modal per-process admission/backpressure
(`MODAL__MAX_CONCURRENT_REQUESTS=2`, `MODAL__QUEUE_TIMEOUT_SECONDS=5`) that fails busy
searches to BM25 without cooldown, removal of forced `LANGFUSE_DEBUG=true`, and Airflow
configured-admin synchronization/legacy `admin` deletion are implemented and verified
offline (`uv run pytest` 549 passed; focused Phase 4 set 122 passed; ruff and mypy clean in
120 source files; `git diff --check` clean; `bash -n airflow/entrypoint.sh` OK; Airflow
2.10.3 CLI commands verified in the built image). No paid calls or deployments were made.
Pending live evidence or owner decisions: rerank `max_length`/candidate pool, warm-GPU
policy, cache TTL/new caches, dynamic batching, full Phase 5 live evaluation/stack
verification, push approval, and T054.

Still owner-gated: T054 real Claude Code/OpenCode MCP check, release checklist (full live
evaluation, provider-terms decision, secrets check), and pushing local commits (`ef10258`
and `b238921` remain local along with the Phase 1-4 commits). Run `make modal-down` after
any live Modal use.
