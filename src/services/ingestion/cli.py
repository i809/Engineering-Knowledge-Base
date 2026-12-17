"""Command line for the knowledge base: add sources, queue runs, work the job queue.

    uv run python -m src.services.ingestion.cli add-url https://cerebras.ai/blog/some-post
    uv run python -m src.services.ingestion.cli add-name "Google DeepMind"
    uv run python -m src.services.ingestion.cli enqueue-all
    uv run python -m src.services.ingestion.cli work
    uv run python -m src.services.ingestion.cli sources
"""

import argparse
import logging
import sys
from typing import List, Optional

from src.config import get_settings
from src.db.factory import make_database
from src.observability.logging import configure_logging
from src.repositories.knowledge import KnowledgeRepository
from src.services.embeddings.sentence_transformers.factory import (
    make_embeddings_service,
    make_models_client,
)
from src.services.ingestion.factory import make_job_worker, make_searchers
from src.services.ingestion.manager import SourceManager
from src.services.langfuse.client import LangfuseTracer


def drain(worker, max_jobs: int) -> List:
    """Run queued jobs until the queue is empty (or max_jobs is reached)."""
    outcomes = []
    while len(outcomes) < max_jobs:
        outcome = worker.run_once()
        if outcome is None:
            break
        outcomes.append(outcome)
    return outcomes


def format_source_row(source) -> str:
    """One line of `sources` output: state, size, active job, last run, last error."""
    flag = "on " if source["enabled"] else "off"
    last_run = source["last_run_at"].strftime("%Y-%m-%d %H:%M") if source["last_run_at"] else "never"
    return (
        f"{flag} {source['domain']:<30} docs={source['document_count']:<5} "
        f"job={source.get('active_job') or '-':<8} last_run={last_run} "
        f"status={source['status']} error={source['last_error'] or '-'}"
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="knowledge")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("add-url").add_argument("url")
    sub.add_parser("add-name").add_argument("name")
    sub.add_parser("enqueue-all")
    work = sub.add_parser("work")
    work.add_argument("--max-jobs", type=int, default=100)
    sub.add_parser("sources")
    args = parser.parse_args(argv)

    configure_logging()
    settings = get_settings()
    database = make_database()
    repo = KnowledgeRepository(database.get_session)
    manager = SourceManager(repo, make_searchers(settings.ingestion))

    if args.command == "add-url":
        result = manager.add_by_url(args.url)
        print(f"{result.domain}: {'queued' if result.queued else 'already has an active run'}")
    elif args.command == "add-name":
        result = manager.add_by_name(args.name)
        print(f"{result.domain}: {'queued' if result.queued else 'already has an active run'}")
    elif args.command == "enqueue-all":
        print("queued:", ", ".join(manager.enqueue_all_enabled()) or "nothing")
    elif args.command == "sources":
        for s in repo.list_sources():
            print(format_source_row(s))
    elif args.command == "work":
        embedder = make_embeddings_service(settings, make_models_client(settings))
        tracer = LangfuseTracer(settings)
        worker = make_job_worker(settings, repo, embedder, tracer=tracer)
        try:
            for outcome in drain(worker, args.max_jobs):
                print(f"job {outcome.job_id[:8]} {outcome.status} {outcome.counts} {outcome.error or ''}")
        finally:
            tracer.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
