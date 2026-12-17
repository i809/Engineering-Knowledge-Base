# Feature Specification: Engineering Knowledge Base

**Feature Branch**: `001-engineering-knowledge-base` (no branch created; work stays on `main`)
**Created**: 2026-12-07
**Status**: Draft
**Input**: User description: "Engineering knowledge base: ingest engineering blogs, docs and research from companies, and answer cross-company questions with citations. Scope is the whole of FIXES.md and Architecture brief.pdf (Phases 1-6, cross-company balancing, failure behaviour, evaluation and observability, pre-done checklist). Record per phase which parts are already built and verified."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Search what companies have already written (Priority: P1)

An engineer asks a question ("how do others handle latency at scale?") and gets the most relevant passages from indexed company blogs, docs and research, each with its title, source company and a working link. Keyword-exact terms and meaning-based matches both work. Sources the owner has disabled never appear.

**Why this priority**: Without trustworthy retrieval nothing else has value; every interface depends on it.

**Independent Test**: Load a few documents from two companies, search by an exact term and by a paraphrase, and confirm the right passages return with links; disable one company and confirm it vanishes from results.

**Acceptance Scenarios**:

1. **Given** indexed documents from several companies, **When** a user searches an exact technical term, **Then** passages containing it rank at the top.
2. **Given** the same index, **When** a user searches with different wording for the same idea, **Then** the relevant passages are still returned.
3. **Given** a disabled source, **When** any search runs, **Then** none of its content appears.
4. **Given** the embedding/reranking container is cold (not running), **When** a search runs, **Then** the search waits for the container to start and returns the full hybrid, reranked answer (no degradation).
5. **Given** the embedding/reranking service is down (unreachable, stopped, rejecting requests, or not up within the cold-start budget), **When** a search runs, **Then** keyword-only results return, clearly marked as degraded.

---

### User Story 2 - Add and maintain sources (Priority: P2)

The owner adds a company by name (the system finds the official site, shows it, and indexes it only after confirmation), or a single page by URL (indexed immediately, no confirmation needed). A daily refresh indexes only new or changed pages. The owner can list sources (name, domain, enabled, document count, last run, last error), disable, re-enable and permanently delete them.

**Why this priority**: The knowledge base is only as good as what it contains, and it must stay current without manual work.

**Independent Test**: Add a company by direct URL, then a second company by name; run the refresh twice and confirm no duplicate documents and that the second run only skips unchanged pages.

**Acceptance Scenarios**:

1. **Given** a page URL, **When** it is added, **Then** it is searchable and filed under its company, or under a built-in "manual" source if no company matches.
2. **Given** a company name, **When** it is added, **Then** the system proposes the official site and indexes nothing until the owner confirms.
3. **Given** an unchanged page, **When** a refresh runs, **Then** it is not re-processed.
4. **Given** one failing page or source, **When** a refresh runs, **Then** all other sources still complete and the failure is recorded.
5. **Given** a source already being refreshed, **When** another refresh is requested, **Then** no second concurrent run starts.

---

### User Story 3 - Ask a question and get a cited answer (Priority: P3)

Through Telegram or the web API, the user asks an engineering question and receives an answer drawn only from retrieved documents, with links built from stored URLs. Broad design questions are split into up to four sub-questions, searched together, retried once if weak, and answered with approaches grouped by company, trade-offs, and clearly labelled suggestions. Out-of-scope questions are declined; when nothing good is found the answer says so.

**Why this priority**: This is the end-user experience, but it depends on stories 1 and 2.

**Independent Test**: Ask one narrow and one broad question; confirm citations resolve to retrieved documents only, the broad answer draws on several companies without naming any, and an off-topic question is declined.

**Acceptance Scenarios**:

1. **Given** indexed content, **When** a question is asked, **Then** every citation corresponds to a document that was actually retrieved.
2. **Given** a broad question, **When** answered, **Then** results span several companies, with no more than 3 per company and 12 in total, and weak results are never padded in.
3. **Given** the answering model is unavailable, **When** a question is asked in chat, **Then** the sources are returned without an answer.
4. **Given** all sub-questions stay weak after one retry, **When** answered, **Then** the answer states that no good source was found and suggests sources to add.

---

### User Story 4 - Use the knowledge base from coding tools (Priority: P4)

A developer in a coding assistant calls tools to search (up to four sub-questions per call), read a document, and list sources; an admin key additionally adds and disables sources. Search returns text, title, link, relevance score and a low-confidence flag. A read-only key cannot change anything; a missing or wrong key is refused.

**Why this priority**: Extends reach to where developers work, once the core is proven.

**Independent Test**: Run the same question from two coding tools with a reader key and confirm cited results; attempt an add with the reader key and confirm refusal.

**Acceptance Scenarios**:

1. **Given** a reader key, **When** the tool searches, **Then** results with links return and no write tool succeeds.
2. **Given** no or a wrong key, **When** any tool is called, **Then** the call is refused.

---

### User Story 5 - Trust the system's behaviour when things fail (Priority: P5)

When a dependency fails, the user gets a reduced but honest service: degraded search is labelled, slow ingestion is deferred and retried, a cache outage is invisible, a tracing outage never blocks a request, and a database outage stops search and ingestion and reports unhealthy.

**Why this priority**: Cheap services scale to zero and providers have quotas; failures are routine, not exceptional.

**Independent Test**: Simulate each failure in the failure table and confirm the stated behaviour.

**Acceptance Scenarios**:

1. **Given** a page provider fails, **When** a page is fetched, **Then** the system backs off and uses the next provider before giving up.
2. **Given** the diagram service fails, **When** a page is indexed, **Then** the text is still indexed.

---

### User Story 6 - Measure quality and operate safely (Priority: P6)

The owner can run a fixed evaluation set before changing models, chunking or prompts, see traces of every search, rerank, model call, tool call and ingestion job, collect thumbs up/down, and finish the pre-release checklist (auth, rate limits, closed ports, backups, full add-index-ask-remove cycle).

**Why this priority**: Needed to change the system with confidence and to release it.

**Independent Test**: Run the evaluation set and obtain retrieval, citation and tool-use scores; follow one question through its trace.

**Acceptance Scenarios**:

1. **Given** the evaluation set, **When** run, **Then** recall, ranking quality, citation validity and correct tool/source actions are reported.
2. **Given** an agentic answer, **When** returned, **Then** it includes a trace ID so feedback can be linked.

---

### Edge Cases

- A page redirects to a private or internal address, or a page contains instructions aimed at the assistant: it is refused or treated as data only.
- A document is shorter than one chunk, contains code blocks with heading-like lines, or has no headings.
- A source has no feed or sitemap and search finds nothing: the run fails visibly rather than succeeding empty.
- The embedding model is cold: ingestion defers instead of storing partial or mixed-model data.
- Two companies share a registrable domain pattern (look-alike domains): only the approved domain is ingested.
- A question names one company: the per-company cap is lifted.
- Cached answers must not outlive a change in sources.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The system MUST store sources, documents, chunks and jobs in one database whose schema is changed only by versioned migrations.
- **FR-002**: Search MUST combine keyword and meaning-based matching, merge them, rerank the top 50, and return text, title, company, link and score.
- **FR-003**: Search MUST never return content from disabled sources.
- **FR-004**: All interfaces (web API, chat, agent, coding-tool server) MUST use the same search and source services.
- **FR-005**: A cold model-service container MUST be waited for (no fallback). Only when the model service is down (unreachable, stopped, rejecting, or not up within the cold-start budget), search MUST fall back to keyword-only results flagged degraded, without a confidence score, and degraded answers MUST NOT be cached.
- **FR-006**: Embeddings from different models MUST never coexist in the index.
- **FR-007**: If only the reranker fails, search MUST return the merged order flagged degraded.
- **FR-008**: Model-service calls from ingestion MUST be batched and tolerate a cold start; failure MUST defer the page for later retry.
- **FR-009**: Source discovery MUST try, in order: feed, sitemap, web search limited to the domain (two providers in order), then a site crawler for sites the others miss; finding nothing MUST be a visible failure.
- **FR-010**: Page fetching MUST try three providers in order, backing off on rate limits before moving on; all failing MUST be reported per provider.
- **FR-011**: Ingestion MUST respect robots.txt and site terms, stay on the approved domain, limit pages and depth, and refuse any private/internal address at every redirect hop.
- **FR-012**: Page text MUST be treated as data, never as instructions.
- **FR-013**: Unchanged pages MUST be skipped; URLs MUST be unique; at most one active run per source; one failing page/source MUST NOT stop others.
- **FR-014**: Pages MUST be chunked by headings into roughly 300-500 token pieces carrying title and heading path, with short documents and code blocks handled correctly.
- **FR-015**: Diagrams and images MUST be described by a cloud document-parsing service, stored as chunks linked to the article and image and flagged machine-generated; logos/icons/banners skipped; each image processed once; failure MUST still index the text. This is adopted only after a 10-diagram quality test.
- **FR-016**: The owner MUST be able to add a source by URL (no confirmation), by name (with confirmation), and have a daily refresh of enabled sources.
- **FR-017**: The chat bot MUST accept commands only from the owner's account, enforced before any source-changing command exists; others MUST be refused.
- **FR-018**: Chat MUST support list sources, add, remove (disable by default; permanent delete asks again), enable, and job status without a language model; free text uses the model only to pick the action.
- **FR-019**: Long ingestions MUST run in the background and report completion.
- **FR-020**: The agent MUST check scope, split broad questions into at most four sub-questions, search, retry weak sub-questions once each, and answer the original question; it MUST cite only retrieved documents with links from stored URLs and carry retrieved items to the answer.
- **FR-021**: A guardrail model failure MUST let the query through and log the failure; per-chunk relevance MUST be judged individually.
- **FR-022**: The server model MUST be a configurable OpenAI-compatible endpoint; the local-model service MUST be removed once unused.
- **FR-023**: The coding-tool server MUST expose search (up to four sub-questions), get document, list sources, add source/URL, disable source; search results MUST include a low-confidence flag; no server model is used on this path.
- **FR-024**: Reader and admin keys MUST be enforced server-side on the coding-tool server and the API; missing or wrong keys MUST be refused.
- **FR-025**: Cross-company results MUST be de-duplicated, keep at least 2 per sub-question where relevant results exist, at most 3 per company (lifted when a company is named), up to 12 total, never padded with weak results.
- **FR-026**: Answers to broad questions MUST group approaches by company with citations and trade-offs, label suggestions as suggestions, and state gaps without adding sources automatically.
- **FR-027**: Cache outages MUST be skipped; trace-service outages MUST NOT block requests; a database outage MUST stop search/ingestion and report unhealthy; cached answers MUST be cleared or versioned when sources change.
- **FR-028**: Every search, rerank, model call, tool call and ingestion job MUST be traced with latency, errors, tokens, model/prompt versions and model-service cost, with secrets excluded; agentic answers MUST return the trace ID; chat feedback (thumbs) MUST be collected.
- **FR-029**: An evaluation set (starting 20-50 tasks) with code-based checks first (recall, ranking, citation validity, correct tool/source action) MUST be runnable offline before model, chunking or prompt changes.
- **FR-030**: Before release: API authentication and rate limits, default passwords changed, database and cache ports unexposed, backup/restore tested, dependency compatibility between scheduler and shared code verified, and one full add-index-ask-remove cycle passed.

### Key Entities

- **Source**: a company or site (name, domain, feed address, enabled, status, last run, last error).
- **Document**: one page (source, URL, title, date, content fingerprint).
- **Chunk**: a heading-scoped passage with its meaning vector; diagram chunks add image link and machine-generated flag.
- **Job**: unit of ingestion work (type, status, error, attempts); one active per source.
- **Evaluation task**: question plus expected sources/actions.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: For the evaluation set's exact-term and paraphrase queries, the expected passage appears in the top 8 at rates set from a first baseline run (starting guess: 90% exact-term, 80% paraphrase; these numbers are not from FIXES.md and are to be tuned). "Relevant" means above the low-confidence reranker threshold.
- **SC-002**: Re-running a refresh on unchanged sources creates zero new documents or chunks and re-processes zero pages.
- **SC-003**: 100% of citations in sampled answers point to documents that were retrieved for that question.
- **SC-004**: With the model service cold, a search waits for the container and returns the full, non-degraded answer (cold start about 30 s with weights cached; budget 180 s). With the service down, a search returns degraded keyword-only results (at most 8 s when the app is stopped, up to the cold-start budget if the container never comes up), and ingestion never stores mixed-model data. *Changed 2026-12-09 by the owner: a cold container is waited for, never papered over with BM25.*
- **SC-005**: A broad question over at least 3 indexed companies returns results from at least 3 companies, with no company above 3 results and no more than 12 total.
- **SC-006**: Disabled sources appear in 0 results across the evaluation set.
- **SC-007**: A request from any non-owner chat account or a reader-key write attempt is refused 100% of the time.
- **SC-008**: Adding a company by direct URL and another by name, then refreshing twice, ends with no duplicate documents.
- **SC-009**: The offline evaluation set runs end to end and reports all code-based checks before any model/chunking/prompt change is accepted.
- **SC-010**: Cost per 1,000 indexed chunks and cold-start time are recorded and the monthly model spend stays within the free allowance (about 30 GPU hours).

## Build Status (verified in repo, 2026-12-07)

| Phase | Built | Verified | Not done / unverified |
|-------|-------|----------|-----------------------|
| 1 Database and search | ParadeDB image, migrations, schema, shared search service, hybrid search and ask routes, health check | App starts on pinned image; DB-level BM25/vector/RRF/disabled-source/cascade tests; search tests | OpenSearch leftovers in Airflow arXiv DAG, `tests/integration/test_services.py`, README, notebooks, agent prompts |
| 2 Modal models | Model service code, authenticated client, cold-start handling, circuit breaker | Client tested over real sockets (13); search degradation tests (8) | Never deployed: GPU memory fit, reranker scoring, cold-start time, latency and cost per 1,000 chunks |
| 3 Ingestion | Heading chunker, safety checks, ingestion service, fetch chain with TinyFish/Parallel/Crawl4AI (cloud first, local fallback), discovery (feed, sitemap, TinyFish/Exa search, Crawl4AI, robots.txt), name resolver, jobs and worker, source manager, CLI, diagram path with LlamaParse adapter, Airflow DAG file | All unit/integration tests pass with fake servers and mutation checks; offline add-by-URL/by-name run twice shows no duplicates; live cloud scrape returns Markdown | Live provider keys never used for extraction quality, rate-limit headers, LlamaParse endpoints, 10-image test, Exa/Parallel storage terms; cloud `scan` blocked by the free plan's 2-concurrent limit during the check; Airflow DAG untested and Airflow 2.10.3 pins SQLAlchemy 1.4 (conflict); arXiv/PDF removal not done |
| 4 Telegram | Old bot code only | 4 legacy tests failing | Owner restriction, source commands, confirmation flows, background jobs |
| 5 Agent and LLM | NIM client and old agent code | 22+2 legacy agent tests failing | Section 3 agent fixes, configurable endpoint wiring, scope/split/retry flow, Ollama removal |
| 6 MCP | Nothing | - | Server, keys, tools |
| §5 Cross-company balancing | Nothing | - | Caps, dedupe, per-sub-question minimums |
| §7 Evaluation and observability | Tracing wrapper only | - | Evaluation set, metrics, feedback, cost tracking |
| §8 Pre-done checklist | Nothing | - | All items |

## Assumptions

- A single owner administers the system; chat access is limited to that owner's account.
- Defaults from FIXES.md are starting values to tune: chunk size 300-500 tokens, 4 sub-questions, 3 per company, 12 total, rerank pool 50.
- Free tiers of search, fetch and parsing providers are sufficient initially; paid fallbacks are added only when a real site needs them.
- Provider storage terms (Exa, Parallel) are unchecked and must be confirmed before their content is saved.
- The server model is NVIDIA NIM through an OpenAI-compatible endpoint; the free-tier alternatives listed in FIXES.md are not adopted.
- Phases are completed in order, each gated by its check and by the owner's confirmation.
