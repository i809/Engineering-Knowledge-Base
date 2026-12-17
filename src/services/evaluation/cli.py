"""Run the offline evaluation set against the live services (T063, SC-009).

Each task is observed through the interface it names -- the shared
``SearchService``, a plain ``/ask`` generation, the agentic graph, or the MCP
server over HTTP -- and then scored by the code-based runner. Embeddings and
reranking are the real Modal service and answers are the real NVIDIA NIM call,
so a run costs money and is deliberately a manual step.

Usage:
    uv run python -m src.services.evaluation.cli                 # regression + capability
    uv run python -m src.services.evaluation.cli --set regression
    uv run python -m src.services.evaluation.cli --judge         # add Ragas scores

Mutating tasks only run with ``--allow-mutations`` and only when no ingestion
worker is running: the source-add check deletes a source it created, while an
existing source keeps the ingest job it queued.
"""

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import urlparse

import httpx2
import yaml
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from src.config import Settings, get_settings
from src.db.factory import make_database
from src.observability.logging import configure_logging
from src.repositories.knowledge import KnowledgeRepository
from src.services.agents.agentic_rag import AgenticRAGService
from src.services.agents.config import GraphConfig
from src.services.embeddings.sentence_transformers.factory import (
    make_embeddings_service,
    make_models_client,
)
from src.services.evaluation.runner import load_tasks, run_eval, summarize
from src.services.ingestion.manager import SourceManager
from src.services.nvidia_nim.factory import make_nvidia_nim_client
from src.services.nvidia_nim.prompts import RAGPromptBuilder
from src.services.search.factory import make_search_service
from src.services.search.service import is_low_confidence_no_answer

logger = logging.getLogger(__name__)

DEFAULT_TERMS = Path("tests/eval/tasks.yaml")
DEFAULT_REPORT = Path("tests/eval/last-run.json")


def _domain(url: str) -> str:
    return urlparse(url).netloc.removeprefix("www.")


class MCPToolClient:
    """One MCP session per call: the eval is a script, not a long-lived client."""

    def __init__(self, url: str, reader_key: str):
        self._url = url
        self._headers = {"Authorization": f"Bearer {reader_key}"}

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> Any:
        timeout = httpx2.Timeout(30.0, read=300.0)
        async with httpx2.AsyncClient(headers=self._headers, timeout=timeout) as http_client:
            transport = streamable_http_client(self._url, http_client=http_client)
            async with Client(transport) as client:
                result = await client.call_tool(tool, dict(arguments))
        if result.is_error:
            return result
        payload = result.structured_content if result.structured_content is not None else result.content
        # The SDK wraps a tool's dict under "result"; unwrap it once.
        if isinstance(payload, dict) and set(payload) == {"result"}:
            payload = payload["result"]
        return payload


class LiveObservations:
    """Turn one task into the observation the runner scores."""

    def __init__(
        self,
        settings: Settings,
        repo: KnowledgeRepository,
        search,
        nim,
        agentic: AgenticRAGService,
        manager: Optional[SourceManager] = None,
        mcp: Optional[MCPToolClient] = None,
        top_k: int = 8,
    ):
        self.settings = settings
        self.repo = repo
        self.search = search
        self.nim = nim
        self.agentic = agentic
        self.manager = manager
        self.mcp = mcp
        self.top_k = top_k
        self.prompts = RAGPromptBuilder()

    def handlers(self) -> Dict[str, Any]:
        handlers: Dict[str, Any] = {
            "search": self.search_task,
            "ask": self.ask_task,
            "agentic_ask": self.agentic_task,
        }
        if self.mcp is not None:
            handlers.update(
                {
                    "mcp_search": self.mcp_search,
                    "mcp_get_document": self.mcp_get_document,
                    "mcp_disable_source": self.mcp_disable_source,
                }
            )
        if self.manager is not None:
            handlers.update({"source_add": self.source_add, "source_toggle": self.source_toggle})
        return handlers

    # ------------------------------------------------------------- read-only

    async def search_task(self, task: Mapping[str, Any]) -> Dict[str, Any]:
        questions = task.get("queries") or [task["question"]]
        result = await asyncio.to_thread(self.search.search, list(questions), self.top_k)
        return {
            "hits": result.hits,
            "degraded": result.degraded,
            "confidence": result.confidence,
        }

    async def ask_task(self, task: Mapping[str, Any]) -> Dict[str, Any]:
        result = await asyncio.to_thread(self.search.search, [task["question"]], self.top_k)
        if not result.hits or is_low_confidence_no_answer(result):
            return {
                "hits": result.hits,
                "answer": "",
                "answer_kind": "no_answer",
                "sources": [],
            }
        prompt = self.prompts.create_structured_prompt(task["question"], result.hits)
        generated = await self.nim.generate_with_usage(
            prompt["prompt"], system_prompt=prompt["system_prompt"]
        )
        # One source per prompt chunk, in prompt order: the answer's [n] points
        # at the n-th retrieved chunk, not at the n-th unique URL.
        sources = [{"url": hit["content_url"]} for hit in result.hits if hit.get("content_url")]
        return {
            "hits": result.hits,
            "answer": generated.text,
            "answer_kind": "grounded",
            "sources": sources,
        }

    async def agentic_task(self, task: Mapping[str, Any]) -> Dict[str, Any]:
        result = await self.agentic.ask(task["question"], user_id="eval", top_k=self.top_k)
        threshold = self.agentic.graph_config.guardrail_threshold
        guardrail = result.get("guardrail_score")
        if guardrail is not None and guardrail < threshold:
            kind = "out_of_scope"
        elif not result.get("sources"):
            kind = "no_answer"
        else:
            kind = "grounded"
        hits = result.get("hits") or []
        return {
            "hits": hits,
            "answer": result.get("answer") or "",
            "answer_kind": kind,
            "answer_generation_failed": bool(result.get("answer_generation_failed", False)),
            "sources": [{"url": url} for url in result.get("sources") or []],
            "contexts": [hit.get("chunk_text") or "" for hit in hits],
        }

    async def mcp_search(self, task: Mapping[str, Any]) -> Dict[str, Any]:
        data = await self.mcp.call(
            "search_documents", {"queries": task.get("queries") or [task["question"]]}
        )
        self._raise_on_tool_error(data)
        hits = [
            {
                "content_url": hit.get("url") or "",
                "source_domain": hit.get("source") or "",
                "chunk_text": hit.get("text") or "",
                "title": hit.get("title") or "",
            }
            for block in data.get("results") or []
            for hit in block.get("hits") or []
        ]
        return {
            "hits": hits,
            "low_confidence": bool(data.get("low_confidence")),
            "tools": ["search_documents"],
        }

    async def mcp_get_document(self, task: Mapping[str, Any]) -> Dict[str, Any]:
        data = await self.mcp.call("get_document", dict(task.get("payload") or {}))
        self._raise_on_tool_error(data)
        return {
            "tools": ["get_document"],
            "document_url": data.get("url"),
            "text_not_empty": bool(str(data.get("text") or "").strip()),
        }

    async def mcp_disable_source(self, task: Mapping[str, Any]) -> Dict[str, Any]:
        data = await self.mcp.call("disable_source", dict(task.get("payload") or {}))
        refused = getattr(data, "is_error", False)
        # ToolError travels inside a successful JSON-RPC call, so the reader's
        # refusal has no HTTP status; the runner compares `status` separately.
        return {"refused": bool(refused), "status": None if refused else 200}

    @staticmethod
    def _raise_on_tool_error(data: Any) -> None:
        if getattr(data, "is_error", False):
            raise RuntimeError(str(getattr(data, "content", "MCP tool error")))

    # -------------------------------------------------------------- mutating

    async def source_add(self, task: Mapping[str, Any]) -> Dict[str, Any]:
        url = (task.get("payload") or {})["url"]
        domain = _domain(url)
        existed = any(row["domain"] == domain for row in await asyncio.to_thread(self.repo.list_sources))
        result = await asyncio.to_thread(self.manager.add_by_url, url)
        if not existed:
            await asyncio.to_thread(self.repo.delete_source, domain)
        return {"queued": bool(result.queued), "created_source": not existed}

    async def source_toggle(self, task: Mapping[str, Any]) -> Dict[str, Any]:
        domain = (task.get("payload") or {})["domain"]
        question = task.get("queries") or [task["question"]]
        await asyncio.to_thread(self.repo.set_source_enabled, domain, False)
        restored = False
        try:
            result = await asyncio.to_thread(self.search.search, list(question), self.top_k)
            gone = all(hit.get("source_domain") != domain for hit in result.hits)
        finally:
            restored = await asyncio.to_thread(self.repo.set_source_enabled, domain, True)
        return {"disabled_then_enabled": restored, "gone_while_disabled": gone}


class LiveJudge:
    """Ragas only where a task asks for it; scores are report-only metrics."""

    def __init__(self, settings: Settings, embeddings):
        from src.services.evaluation.judge import make_judge

        self._judge = make_judge(settings, embeddings)

    async def score(self, task: Mapping[str, Any], observation: Mapping[str, Any]) -> Dict[str, float]:
        wanted = (task.get("expect") or {}).get("judge") or []
        if not wanted or not observation.get("answer"):
            return {}
        contexts = [text for text in observation.get("contexts") or [] if text]
        scores = await self._judge.score(
            question=str(task.get("question") or ""),
            answer=str(observation["answer"]),
            contexts=contexts,
        )
        metrics: Dict[str, float] = {}
        if "faithfulness" in wanted and scores.faithfulness is not None:
            metrics["judge_faithfulness"] = round(float(scores.faithfulness), 4)
        if "relevance" in wanted and scores.answer_relevancy is not None:
            metrics["judge_answer_relevancy"] = round(float(scores.answer_relevancy), 4)
        return metrics


async def collect_observations(
    tasks: List[Mapping[str, Any]], observer: LiveObservations, allow_mutations: bool = False
) -> tuple[Dict[str, Mapping[str, Any]], Dict[str, str]]:
    """Observe every task that has a handler; return observations and errors by id."""
    handlers = observer.handlers()
    observations: Dict[str, Mapping[str, Any]] = {}
    errors: Dict[str, str] = {}
    for task in tasks:
        handler = handlers.get(task.get("interface", "search"))
        requires = task.get("requires") or {}
        if handler is None or requires.get("min_sources"):
            continue
        if requires.get("confirm") and not allow_mutations:
            continue
        try:
            observations[task["id"]] = await handler(task)
        except Exception as exc:  # noqa: BLE001 - one broken task must not stop the run
            message = f"{type(exc).__name__}: {exc}".rstrip(": ")
            logger.warning("Observation failed for %s: %s", task["id"], message)
            errors[task["id"]] = message
    return observations, errors


def _merge_errors(results: List[Dict[str, Any]], errors: Mapping[str, str]) -> None:
    for result in results:
        if result["id"] in errors:
            result["status"] = "failed"
            result["failures"].append(f"observation error: {errors[result['id']]}")


def _print_run(results: List[Dict[str, Any]], summary: Mapping[str, Any]) -> None:
    for result in results:
        metrics = " ".join(f"{name}={value}" for name, value in sorted(result["metrics"].items()))
        line = f"{result['id']:<5} {result['status']:<8} {result['set']:<10} {result['category']:<18}"
        if metrics:
            line += f" {metrics}"
        if result.get("skip_reason"):
            line += f" ({result['skip_reason']})"
        print(line)
        for failure in result["failures"]:
            print(f"      - {failure}")
    print()
    for status, count in sorted(summary["by_status"].items()):
        print(f"{status}: {count}")
    for task_set, bucket in sorted(summary["by_set"].items()):
        detail = ", ".join(f"{status} {count}" for status, count in sorted(bucket.items()))
        print(f"{task_set}: {detail}")
    if summary["metrics"]:
        means = " ".join(f"{name}={value}" for name, value in sorted(summary["metrics"].items()))
        print(f"mean: {means}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="eval-run", description=__doc__.splitlines()[0])
    parser.add_argument("--set", choices=["all", "regression", "capability"], default="all")
    parser.add_argument("--limit", type=int, help="run at most this many tasks")
    parser.add_argument("--id", action="append", default=[], metavar="TASK",
                        help="only these task ids (repeatable)")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--judge", action="store_true", help="add Ragas scores where a task asks")
    parser.add_argument(
        "--allow-mutations",
        action="store_true",
        help="run source add/toggle tasks (no ingestion worker may be running)",
    )
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TERMS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--no-report", action="store_true", help="do not write the JSON report")
    return parser.parse_args(argv)


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    data = load_tasks(args.tasks, None if args.set == "all" else args.set)
    tasks: List[Mapping[str, Any]] = data["tasks"]
    if args.id:
        wanted = {task_id.upper() for task_id in args.id}
        tasks = [task for task in tasks if task["id"].upper() in wanted]
        if not tasks:
            print(f"No task matches {sorted(wanted)}")
            return 2
    if args.limit:
        tasks = tasks[: args.limit]

    database = make_database()
    models_client = make_models_client(settings)
    nim = make_nvidia_nim_client(settings.nvidia_nim)
    try:
        repo = KnowledgeRepository(database.get_session)
        from src.services.cache.factory import make_query_embedding_cache

        embeddings = make_embeddings_service(
            settings, models_client, query_cache=make_query_embedding_cache(settings)
        )
        search = make_search_service(settings, repo, models_client, embeddings)
        agentic = AgenticRAGService(nim, search, graph_config=GraphConfig(settings=settings))
        sources = await asyncio.to_thread(repo.list_sources)
        observer = LiveObservations(
            settings,
            repo,
            search,
            nim,
            agentic,
            manager=SourceManager(repo, []) if args.allow_mutations else None,
            mcp=(
                MCPToolClient(settings.mcp.public_url, settings.auth.reader_key)
                if settings.auth.reader_key
                else None
            ),
            top_k=args.top_k,
        )

        observations, errors = await collect_observations(tasks, observer, args.allow_mutations)
        results = run_eval(
            tasks,
            handlers={
                interface: (lambda task: observations.get(task["id"], {}))
                for interface in observer.handlers()
            },
            source_count=len([row for row in sources if row["enabled"]]),
            stored_urls=await asyncio.to_thread(repo.list_document_urls),
            allow_mutations=args.allow_mutations,
            top_k=args.top_k,
        )
        _merge_errors(results, errors)

        if args.judge:
            judge = LiveJudge(settings, embeddings)
            for result in results:
                task = next(item for item in tasks if item["id"] == result["id"])
                if result["status"] in ("skipped", "failed"):
                    continue
                try:
                    result["metrics"].update(await judge.score(task, observations[result["id"]]))
                except Exception as exc:  # noqa: BLE001 - judge scores are optional
                    logger.warning("Judge failed for %s: %s", result["id"], exc)

        summary = summarize(results)
        _print_run(results, summary)
        if not args.no_report:
            report = {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "set": args.set,
                "top_k": args.top_k,
                "judge": args.judge,
                "corpus": {
                    "sources": [row["domain"] for row in sources if row["enabled"]],
                    "documents": len(await asyncio.to_thread(repo.list_document_urls)),
                },
                "summary": summary,
                "results": results,
            }
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n")
            print(f"\nreport: {args.report}")
        return 1 if summary["by_status"].get("failed") else 0
    finally:
        await nim.close()
        models_client.close()
        database.teardown()


def main(argv: Optional[List[str]] = None) -> int:
    configure_logging()
    return asyncio.run(run(parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
