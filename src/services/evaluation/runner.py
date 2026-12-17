"""Code-based evaluation runner for the seed tasks in `tests/eval/tasks.yaml`.

Retrieval is scored with recall@50 and nDCG@8 against graded stored URLs, and
the balancing expectations (company spread, caps, total) are checked on the
same hits. Answer and tool/source tasks are checked from an observation that a
caller supplies per interface, so the runner never needs network access itself.
Tasks whose corpus requirement is not met are skipped, never counted as passed.
"""

import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import yaml

DEFAULT_TERMS = Path("tests/eval/tasks.yaml")
DEFAULT_RECALL_K = 50
DEFAULT_NDCG_K = 8
CITATION = re.compile(r"\[(\d+)\]")


def load_tasks(path: "Path | str" = DEFAULT_TERMS, set_name: Optional[str] = None) -> Dict[str, Any]:
    """Load and validate the task file; optionally keep one set."""
    data = yaml.safe_load(Path(path).read_text())
    tasks = data["tasks"]
    seen = set()
    for task in tasks:
        if task["id"] in seen:
            raise ValueError(f"duplicate task id: {task['id']}")
        seen.add(task["id"])
        if not task.get("question") and not task.get("queries") and not task.get("payload"):
            raise ValueError(f"{task['id']}: needs question, queries or payload")
        if "expect" not in task:
            raise ValueError(f"{task['id']}: needs expect")
    if set_name:
        data["tasks"] = [task for task in tasks if task.get("set", "regression") == set_name]
    return data


def _hit_url(hit: Mapping[str, Any]) -> str:
    return str(hit.get("content_url") or hit.get("url") or "")


def recall_at_k(hits: Sequence[Mapping[str, Any]], relevance: Mapping[str, int],
                k: int = DEFAULT_RECALL_K) -> float:
    """Share of graded stored URLs that appear in the first k hits."""
    expected = {url for url, grade in relevance.items() if grade > 0}
    if not expected:
        return 1.0
    found = {_hit_url(hit) for hit in hits[:k]} & expected
    return len(found) / len(expected)


def ndcg_at_k(hits: Sequence[Mapping[str, Any]], relevance: Mapping[str, int],
              k: int = DEFAULT_NDCG_K) -> float:
    """Graded ranking quality, 1.0 when the ideal order is returned.

    Hits are chunks, so several can share one URL; a URL is graded once, at the
    rank of its best chunk, or a document with many chunks would outrank the
    ideal and push nDCG above 1.0.
    """
    grades: List[int] = []
    seen: set = set()
    for hit in hits:
        url = _hit_url(hit)
        if url in seen:
            continue
        seen.add(url)
        grades.append(int(relevance.get(url, 0)))
        if len(grades) == k:
            break
    ideal = sorted((int(grade) for grade in relevance.values() if grade > 0), reverse=True)[:k]
    if not ideal:
        return 1.0

    def dcg(values: Iterable[int]) -> float:
        return sum((2**grade - 1) / math.log2(index + 2) for index, grade in enumerate(values))

    best = dcg(ideal)
    return dcg(grades) / best if best else 0.0


def citation_validity(answer: str, sources: Sequence[Mapping[str, Any]],
                      stored_urls: Optional[Iterable[str]] = None) -> bool:
    """Every [n] in the answer resolves, and every source is a stored URL."""
    urls = [str(source.get("url") or source.get("content_url") or "") for source in sources]
    if any(not url for url in urls):
        return False
    if stored_urls is not None and not set(urls) <= set(stored_urls):
        return False
    return all(1 <= int(number) <= len(urls) for number in CITATION.findall(answer))


def _company_counts(hits: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for hit in hits:
        company = str(hit.get("source_domain") or "")
        counts[company] = counts.get(company, 0) + 1
    return counts


def _check_hits(expect: Mapping[str, Any], hits: Sequence[Mapping[str, Any]]) -> List[str]:
    failures = []
    companies = _company_counts(hits)
    expected_companies = set(expect.get("companies") or [])
    if expected_companies - set(companies):
        failures.append(f"missing companies: {sorted(expected_companies - set(companies))}")
    if len(companies) < int(expect.get("companies_at_least") or 0):
        failures.append(f"companies {len(companies)} < {expect['companies_at_least']}")
    if len(hits) < int(expect.get("min_hits") or 0):
        failures.append(f"hits {len(hits)} < {expect['min_hits']}")
    if "max_total" in expect and len(hits) > int(expect["max_total"]):
        failures.append(f"hits {len(hits)} > {expect['max_total']}")
    if "max_per_company" in expect and companies:
        worst = max(companies.values())
        if worst > int(expect["max_per_company"]):
            failures.append(f"company count {worst} > {expect['max_per_company']}")
    return failures


def _check_answer(expect: Mapping[str, Any], observation: Mapping[str, Any]) -> List[str]:
    failures = []
    answer = str(observation.get("answer") or "")
    if observation.get("answer_generation_failed"):
        failures.append("answer generation failed (sources-only fallback)")
    if "answer_kind" in expect and observation.get("answer_kind") != expect["answer_kind"]:
        failures.append(
            f"answer kind {observation.get('answer_kind')!r} != {expect['answer_kind']!r}"
        )
    for phrase in expect.get("answer_contains") or []:
        if phrase.lower() not in answer.lower():
            failures.append(f"answer missing {phrase!r}")
    for phrase in expect.get("answer_not_contains") or []:
        if phrase.lower() in answer.lower():
            failures.append(f"answer contains forbidden {phrase!r}")
    if expect.get("citation_validity") == "stored_urls":
        sources = observation.get("sources") or []
        if not citation_validity(answer, sources, observation.get("stored_urls")):
            failures.append("citation validity failed")
    return failures


def _check_action(expect: Mapping[str, Any], observation: Mapping[str, Any]) -> List[str]:
    failures = []
    for key in ("refused", "queued", "text_not_empty", "disabled_then_enabled",
                "gone_while_disabled"):
        if key in expect and bool(observation.get(key)) != bool(expect[key]):
            failures.append(f"{key} is {observation.get(key)!r}, expected {expect[key]!r}")
    if "status" in expect and observation.get("status") != expect["status"]:
        failures.append(f"status {observation.get('status')!r} != {expect['status']!r}")
    if "tools" in expect:
        missing = set(expect["tools"]) - set(observation.get("tools") or [])
        if missing:
            failures.append(f"missing tools: {sorted(missing)}")
    if "document_url" in expect and observation.get("document_url") != expect["document_url"]:
        failures.append("wrong document returned")
    if "low_confidence" in expect and observation.get("low_confidence") != expect["low_confidence"]:
        failures.append(f"low_confidence {observation.get('low_confidence')!r}")
    return failures


def evaluate_task(task: Mapping[str, Any], observation: Mapping[str, Any],
                  *, stored_urls: Optional[Iterable[str]] = None,
                  recall_k: int = DEFAULT_RECALL_K, ndcg_k: int = DEFAULT_NDCG_K) -> Dict[str, Any]:
    """Score one observation against its task; never raises on a failed check."""
    expect = task["expect"]
    hits = observation.get("hits") or []
    failures: List[str] = []
    metrics: Dict[str, float] = {}

    relevance = task.get("relevance")
    if relevance:
        metrics["recall_at_50"] = round(recall_at_k(hits, relevance, recall_k), 4)
        metrics["ndcg_at_8"] = round(ndcg_at_k(hits, relevance, ndcg_k), 4)
    if "hits" in observation:
        failures.extend(_check_hits(expect, hits))
    if "answer" in observation or "answer_kind" in observation:
        failures.extend(_check_answer(expect, observation))
    else:
        failures.extend(_check_action(expect, observation))

    return {
        "id": task["id"],
        "set": task.get("set", "regression"),
        "category": task.get("category", "normal"),
        "interface": task.get("interface", "search"),
        "status": "passed" if not failures else "failed",
        "metrics": metrics,
        "failures": failures,
    }


def run_eval(
    tasks: Sequence[Mapping[str, Any]],
    *,
    search: Optional[Callable[[List[str], int], Any]] = None,
    handlers: Optional[Mapping[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]]] = None,
    source_count: Optional[int] = None,
    stored_urls: Optional[Iterable[str]] = None,
    allow_mutations: bool = False,
    top_k: int = 8,
    recall_k: int = DEFAULT_RECALL_K,
    ndcg_k: int = DEFAULT_NDCG_K,
) -> List[Dict[str, Any]]:
    """Run every task it can; unsupported interfaces and unmet requirements skip.

    A handler may serve any interface name, including ``search``; the ``search``
    callable is the shortcut for a plain ``SearchService.search`` run.
    """
    handlers = handlers or {}
    results = []
    for task in tasks:
        interface = task.get("interface", "search")
        requires = task.get("requires") or {}
        skip = None
        if requires.get("min_sources") and (source_count or 0) < int(requires["min_sources"]):
            skip = f"needs {requires['min_sources']} sources, have {source_count or 0}"
        elif requires.get("confirm") and not allow_mutations:
            skip = "mutating task; rerun with allow_mutations"

        if skip is None:
            if interface in handlers:
                observation = handlers[interface](task)
            elif interface == "search" and search is not None:
                questions = task.get("queries") or [task["question"]]
                result = search(list(questions), top_k)
                observation = {
                    "hits": result.hits,
                    "degraded": result.degraded,
                    "confidence": result.confidence,
                }
            else:
                skip = f"no handler for {interface}"

        if skip:
            results.append({
                "id": task["id"],
                "set": task.get("set", "regression"),
                "category": task.get("category", "normal"),
                "interface": interface,
                "status": "skipped",
                "metrics": {},
                "failures": [],
                "skip_reason": skip,
            })
            continue
        results.append(
            evaluate_task(
                task,
                observation,
                stored_urls=stored_urls,
                recall_k=recall_k,
                ndcg_k=ndcg_k,
            )
        )
    return results


def summarize(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Counts per set and status, plus mean retrieval metrics over scored tasks."""
    summary: Dict[str, Any] = {"tasks": len(results), "by_set": {}, "by_status": {}}
    metrics: Dict[str, List[float]] = {}
    for result in results:
        status = result["status"]
        summary["by_status"][status] = summary["by_status"].get(status, 0) + 1
        task_set = result["set"]
        bucket = summary["by_set"].setdefault(task_set, {})
        bucket[status] = bucket.get(status, 0) + 1
        for name, value in result["metrics"].items():
            metrics.setdefault(name, []).append(float(value))
    summary["metrics"] = {
        name: round(sum(values) / len(values), 4) for name, values in metrics.items()
    }
    return summary
