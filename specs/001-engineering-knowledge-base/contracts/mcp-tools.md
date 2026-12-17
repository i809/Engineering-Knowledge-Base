# MCP tools (planned, Phase 6)

| Tool | Input | Output | Key |
|------|-------|--------|-----|
| search_documents | `queries` (1-4 sub-questions), optional `source` | per sub-question: text, title, URL, rerank score; `low_confidence` flag | Reader |
| get_document | `url` | full stored document | Reader |
| list_sources | none | name, domain, enabled, count, last run, last error | Reader |
| add_source | `url` or `name` | queued job or confirmation request | Admin |
| disable_source | `domain` | ok | Admin |

Rules: no server LLM; description tells the client model when to split and to reword weak sub-questions once; admin writes still need the user's approval in the client; re-enable, delete and job status stay in Telegram.
