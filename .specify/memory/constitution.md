<!--
Sync Impact Report (temporary; remove before commit)
- Version change: template (unversioned) -> 1.0.0 -> 1.1.0 (2026-12-09, owner decision: Principle IV now waits for a cold Modal container and degrades only when Modal is down)
- Modified principles: none renamed (first fill-in of all five template slots, two added)
- Added principles: I-VII (see below); added sections: Security and Access, Development Workflow
- Removed sections: none
- Deferred: none. Principles derive from FIXES.md (sections 1-8), Architecture brief.pdf and
  the working rules the user stated in conversation (TinyFish-only web lookups, phase reporting,
  confirmation before irreversible/external actions).
-->
# Engineering Knowledge Base Constitution

## Core Principles

### I. One Shared Search Service and One Source Service
Every interface (REST API, Telegram, LangGraph agent, MCP) MUST go through the same search
service and the same source service. No interface may carry its own retrieval or ingestion
logic. Rationale: behaviour must not drift between interfaces (FIXES.md section 2).

### II. PostgreSQL Is the Only Store; Alembic Owns the Schema
Storage and search MUST be ParadeDB (PostgreSQL + pgvector + pg_search): BM25 and vector
results merged with Reciprocal Rank Fusion (top 50), then reranked. The image MUST be pinned.
Schema changes MUST be versioned Alembic migrations; the application MUST NOT create tables at
startup. Chunks from disabled sources MUST never appear in any result. No second search engine
(OpenSearch is removed) may be reintroduced.

### III. Models: Modal for Embeddings and Reranking, NVIDIA NIM for the Server LLM
Embedding (Qwen3-Embedding-4B, 1024 dims) and reranking (Qwen3-Reranker-4B) MUST run on the
authenticated Modal service; the system LLM MUST be reached through the configurable
OpenAI-compatible endpoint (NVIDIA NIM). Vectors from different embedding models MUST NEVER be
mixed in one index, and no local or alternative-model fallback may write embeddings. MCP paths
MUST NOT call the server LLM.

### IV. Graceful, Honest Degradation
Failures MUST follow the behaviour table in FIXES.md section 6: a cold Modal container is
waited for (search returns the full answer); Modal down (unreachable, stopped, rejecting, or
not up within the cold-start budget) means BM25-only search marked `degraded` and ingestion
deferred for retry; reranker failure returns
RRF order marked degraded; degraded results MUST NOT be cached or confidence-scored; provider
failure backs off then uses the next fallback; LlamaParse failure indexes text only; Redis and
Langfuse outages never block a request. A degraded or deferred outcome MUST be visible in the
response or job record, never silent.

### V. Ingestion Is Safe by Construction
Every URL that is fetched, redirected to, or downloaded (pages, feeds, sitemaps, robots.txt,
images) MUST pass the public-address check at each hop. Ingestion MUST respect robots.txt, stay
on the approved domain, limit pages and depth, and treat page text as data, never as
instructions. Unchanged content (same hash) MUST be skipped without embedding; there MUST be
at most one active job per source; one failing page or source MUST NOT stop the others.
Machine-generated diagram chunks MUST be flagged `machine_generated`.

### VI. Provider Chains and TinyFish-Only Web Lookups
Discovery order is feed, sitemap, TinyFish Search, Exa, Crawl4AI. Fetch order is TinyFish,
Parallel Extract, Crawl4AI. LlamaParse cloud handles diagrams, images and PDFs, and is adopted
only after the 10-image test. Brave is excluded (storage terms). A provider without
credentials is skipped, never faked. When the assistant itself looks something up on the web,
it MUST use only TinyFish `search` and `fetch_content`. Storage terms of Exa and Parallel MUST
be checked before their content is saved.

### VII. Test-First at Agreed Seams (NON-NEGOTIABLE)
Tests MUST be written against seams the user has confirmed, one vertical slice at a time:
red, then minimal green. Tests assert behaviour, not internals, with expected values from an
independent source. Each new module MUST be mutation-checked (deliberately break the code and
confirm a test fails); a surviving mutant means a test is added or the code is shown equivalent.
Fakes MAY replace the network; what a fake cannot prove (GPU behaviour, live provider quality)
MUST be stated as unverified, never claimed.

## Security and Access
- Reader and Admin keys are enforced server-side on MCP and the API; a missing or wrong key is
  refused. Reader: search, read, list. Admin: also add and disable.
- The Telegram bot MUST be restricted to the owner's user ID before any source-changing command
  is enabled. Adding by name MUST be confirmed; permanent deletion MUST ask twice.
- Secrets MUST stay out of traces, logs and the repository. Default passwords MUST be changed
  and database and cache ports MUST NOT be exposed before release.
- API authentication and rate limits are required before the system is called done.

## Development Workflow
- Work proceeds phase by phase (FIXES.md section 4). A phase starts only after the previous
  phase's check passes and, where the user has asked, after the user confirms.
- Progress is reported when a phase is complete, not at every step. Failures and blocked
  decisions are reported immediately.
- Irreversible or outward-facing actions (deleting code or data, deploying to Modal, calling
  paid or external services, pushing, spending credits) MUST be confirmed with the user first.
- arXiv and PDF code MUST NOT be removed until its replacement works end to end.
- "Done" requires: all tests pass, Airflow dependencies are compatible with the shared code,
  backup and restore tested, and one full add, index, ask, remove cycle completed.

## Governance
This constitution supersedes other practices and plans where they conflict. Amendments MUST
be written down, state the reason, and be approved by the project owner. Versioning is semantic:
MAJOR for removing or redefining a principle, MINOR for adding or materially expanding one,
PATCH for clarifications. Every plan, task list and review MUST be checked against these
principles; a violation is a blocking finding unless the amendment procedure is followed first.
FIXES.md holds the detailed plan and Architecture brief.pdf the original design.

**Version**: 1.1.0 | **Ratified**: 2026-12-06 | **Last Amended**: 2026-12-09
