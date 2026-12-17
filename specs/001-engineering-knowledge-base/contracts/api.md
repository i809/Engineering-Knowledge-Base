# HTTP API contract (existing unless marked planned)

| Method / path | Purpose | Auth |
|---------------|---------|------|
| GET `/api/v1/ping` | Health: database, NIM, Modal (configured only), cache | none |
| POST `/api/v1/knowledge/hybrid-search` | Body `{query, top_k, source_domain?}` -> hits with `rerank_score`, plus `degraded`, `confidence` | Reader (planned) |
| GET `/api/v1/knowledge/sources` | Sources with counts | Reader (planned) |
| POST `/api/v1/ask` | RAG answer with `sources`, `chunks_used`, `search_mode`, `degraded` | Reader (planned) |
| POST `/api/v1/stream` | Same, server-sent events | Reader (planned) |
| POST `/api/v1/ask-agentic` | LangGraph answer; response adds `trace_id` (planned) | Reader (planned) |
| POST/DELETE sources (add, disable) | Source changes (planned) | Admin |

Rules: missing or wrong key -> 401; reader key on a write -> 403; degraded responses are never cached.
