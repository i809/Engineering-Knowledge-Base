# Third-party provider terms and commercial-use risk

**Purpose**: a standing record of what each provider's terms say about storing their output, and what must be resolved before this system is offered to other people as a product. Not legal advice; clauses were read from the providers' own pages on the date shown. Re-check before any commercial launch, because terms change.

**Owner decision (2026-12-07)**: use all configured providers for personal, single-owner use now and accept the risks below. Revisit before any sale, sharing, or multi-user deployment.

| Provider | Role | Clause (quoted from source) | Source | Checked | Risk if sold as a product | Action before selling |
|----------|------|------------------------------|--------|---------|---------------------------|-----------------------|
| Parallel Extract | Fetch fallback (stores extracted page text) | "(ii) Customer shall not copy, cache, or store any significant portion of any Customer Output to create the AI and Data [Selling Services]" and not "divert requests of Authorized Users away from the Services (such as by making available Customer Outputs from previous queries for future uses ...)" | https://parallel.ai/customer-terms.md | 2026-12-07 | HIGH: our index is a store of their output reused for later queries | Get written permission, or remove Parallel from the fetch chain. Definition of "AI and Data Selling Services" was not read in full |
| Exa | Discovery search (URLs only; page content is not taken from Exa) | "download, modify, copy, distribute ... reproduce, duplicate ... any information contained on, or obtained from or through, the Services, except for temporary files ... cached by your web browser", unless permitted in writing | https://exa.ai/assets/Exa_Labs_Terms_of_Service.pdf (undated "Exa Labs" ToS) | 2026-12-07 | MEDIUM: only URLs are kept, but they are still information obtained from the service. A separate API agreement may exist and was not found | Obtain the API/commercial agreement or written confirmation |
| TinyFish (Search, Fetch) | Primary search and fetch | NOT CHECKED | - | - | UNKNOWN | Read terms before first live use and before any sale |
| LlamaParse | Diagram and image descriptions (stored, flagged machine-generated) | NOT CHECKED | - | - | UNKNOWN | Read terms; confirm outputs may be stored and shown to others |
| Crawl4AI | Self-hosted fallback | Apache 2.0 licence; no service terms | project licence | 2026-12-07 | LOW (site terms still apply) | none |
| NVIDIA NIM | Answer generation | NOT CHECKED (hosted API terms differ from self-hosted NIM licence) | - | - | UNKNOWN | Read API terms for commercial use |
| Modal | Hosts our own embedding/reranker | Our code and models; Qwen3 model licences not checked | - | - | LOW-UNKNOWN | Check Qwen3 licence (Apache 2.0 expected) |

## Website content itself
The pages we ingest belong to their publishers. For a product: check each company's site terms and copyright position on storing and quoting excerpts, keep robots.txt compliance (already enforced), and always link to the original (already required in answers).

## Where the code touches these
- Fetch chain: `src/services/ingestion/factory.py::make_fetcher` (TinyFish, then Parallel, then Crawl4AI). To stop using Parallel, leave `INGESTION__PARALLEL_API_KEY` empty.
- Discovery search: `make_searchers` (TinyFish, then Exa). To stop using Exa, leave `INGESTION__EXA_API_KEY` empty.
- Diagrams: `make_describer`; leave `INGESTION__LLAMAPARSE_API_KEY` empty to disable.
