# Quickstart: validation scenarios

Prerequisites: Docker, `uv sync`, `.env` from `.env.example`.

1. **Schema and search (Phase 1)**: `docker compose up -d postgres`, `uv run alembic upgrade head`, `uv run pytest tests/integration tests/unit -q`. Expect all pass.
2. **Modal (Phase 2, needs the owner)**: follow `modal_app/README.md`, then `uv run python modal_app/benchmark.py --gpu-hourly 0.99`. Record results in FIXES.md.
3. **Ingestion (Phase 3)**: set provider keys; `uv run python -m src.services.ingestion.cli add-url https://cerebras.ai/blog/<post>`; `add-name "Google DeepMind"`; `work`; `sources`. Repeat `enqueue-all` and `work`; document counts must not grow.
4. **Search**: POST `/api/v1/knowledge/hybrid-search` with an exact term and a paraphrase; stop Modal config to see `degraded: true`.
5. **Telegram / agent / MCP (Phases 4-6)**: scenarios in `contracts/`; reader key must fail every write.
6. **Evaluation (section 7)**: run the evaluation set offline before any model, chunking or prompt change.
7. **Release (section 8)**: full add -> index -> ask -> remove cycle; backup/restore test; ports unexposed.
