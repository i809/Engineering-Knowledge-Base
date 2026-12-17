# Data Model

Canonical definitions live in `src/models/knowledge.py` and `alembic/versions/0001_knowledge_schema.py`.

## Source (`sources`)
| Field | Type | Constraints |
|-------|------|-------------|
| id | UUID | PK |
| name | text | required |
| domain | text | required, unique (registrable domain, e.g. `cerebras.ai`) |
| feed_url | text | nullable |
| enabled | bool | required, default true |
| status | text | required, default `idle` (`idle`/`error`) |
| last_run_at | timestamptz | nullable |
| last_error | text | nullable |

## Document (`documents`)
| Field | Type | Constraints |
|-------|------|-------------|
| id | UUID | PK |
| source_id | UUID | FK sources, cascade delete |
| url | text | required, unique |
| title | text | required |
| authors | JSON | nullable |
| published_date | timestamptz | nullable |
| content_type | text | required (`blog`/`documentation`/`research`) |
| content_hash | text | required; equal hash means skip |

## Chunk (`chunks`)
| Field | Type | Constraints |
|-------|------|-------------|
| id | UUID | PK |
| document_id | UUID | FK documents, cascade delete |
| chunk_index | int | required |
| heading | text | nullable (heading path "H2 > H3") |
| chunk_text | text | required |
| embedding | vector(1024) | nullable; one model only |
| is_diagram | bool | required, default false |
| image_url | text | nullable; set for diagram chunks |
| machine_generated | bool | required, default false; true for diagram chunks |
| chunk_metadata | JSON | nullable |

Indexes: HNSW (cosine) on `embedding`; ParadeDB BM25 on `heading` + `chunk_text` (English stemming).

## Job (`jobs`)
| Field | Type | Constraints |
|-------|------|-------------|
| id | UUID | PK |
| type | text | `ingest_source` or `ingest_url` |
| status | text | `queued` -> `running` -> `done`/`failed` |
| source_id | UUID | nullable FK, cascade delete |
| payload | JSON | e.g. `{"url": ...}` |
| error | text | nullable |
| attempts | int | required, default 0 |
| started_at / finished_at | timestamptz | nullable |

Constraint: unique partial index allows at most one job in `queued`/`running` per non-null `source_id`.

## Planned additions (not built)
- Evaluation task: question, expected sources, expected action, category (regression/capability).
- Feedback: trace ID, rating, optional comment (Telegram thumbs).
- API key records are settings, not rows.

## State transitions
Job: queued -> running (claim, SKIP LOCKED) -> done | failed. Source status: idle <-> error (set by the last job). Page: created -> updated (hash changed) | unchanged (skipped) | deferred (embedding unavailable, nothing stored).
