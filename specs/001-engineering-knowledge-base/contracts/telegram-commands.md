# Telegram commands (planned, Phase 4)

Only the configured owner user ID is served; every other account is refused before any handler runs.

| Command / text | LLM? | Behaviour |
|----------------|------|-----------|
| `/sources` or "list sources" | no | name, domain, enabled, doc count, last run, last error |
| `/add <url>` | no | page ingested now; filed under its source or `manual` |
| "add Google DeepMind" | picks action only | resolves official site, shows it, indexes after confirmation |
| `/remove <domain>` | no | disables; permanent delete asks again |
| `/enable <domain>` | no | re-enables |
| `/jobs` | no | job status |
| free-text question | yes | agent answer with citations, or sources only if the LLM is down |
