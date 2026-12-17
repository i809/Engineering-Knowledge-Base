"""Cross-company balancing for a post-rerank result set.

Only a request with several sub-questions is balanced: each sub-question keeps
its own ordering, the same chunk is returned once, weak hits are never added
just to fill a quota, a company is capped (lifted when the question names it),
and the answer is limited to twelve passages.
"""

import re
from typing import Any, Callable, Container, Dict, Iterable, List, Mapping, Optional, Sequence, Set

DEFAULT_MAX_PER_COMPANY = 3
DEFAULT_MIN_PER_GROUP = 2
DEFAULT_MAX_TOTAL = 12


def _key(hit: Mapping[str, Any]) -> str:
    return str(hit.get("id") or hit.get("content_url") or (hit.get("chunk_text") or "")[:80])


def _company(hit: Mapping[str, Any]) -> str:
    return str(hit.get("source_domain") or "")


def _is_relevant(hit: Mapping[str, Any], threshold: Optional[float]) -> bool:
    if threshold is None:
        return True
    score = hit.get("rerank_score")
    # No score means a degraded search: without a reranker every hit is admissible.
    return score is None or float(score) >= threshold


def _ranked_candidates(
    groups: Sequence[Sequence[Mapping[str, Any]]], threshold: Optional[float]
) -> List[List[tuple]]:
    """Per group, the relevant hits in order, with duplicates removed."""
    seen: Set[str] = set()
    ranked: List[List[tuple]] = []
    for index, group in enumerate(groups):
        candidates = []
        for rank, hit in enumerate(group):
            if not _is_relevant(hit, threshold):
                continue
            key = _key(hit)
            if key in seen:
                continue
            seen.add(key)
            candidates.append((index, rank, hit))
        ranked.append(candidates)
    return ranked


def _select(
    ranked: List[List[tuple]],
    *,
    named_companies: Container[str],
    max_per_company: int,
    min_per_group: int,
    max_total: int,
) -> List[tuple]:
    selected: List[tuple] = []
    per_company: Dict[str, int] = {}

    def take(candidate: tuple) -> bool:
        if len(selected) >= max_total:
            return False
        company = _company(candidate[2])
        if company not in named_companies and per_company.get(company, 0) >= max_per_company:
            return False
        per_company[company] = per_company.get(company, 0) + 1
        selected.append(candidate)
        return True

    def pull(quota: Callable[[int], int]) -> None:
        """Round-robin one candidate per group, so every question is represented."""
        taken = [0] * len(ranked)
        while len(selected) < max_total:
            progressed = False
            for index, group in enumerate(ranked):
                if taken[index] >= quota(index):
                    continue
                while pointers[index] < len(group):
                    candidate = group[pointers[index]]
                    pointers[index] += 1
                    if take(candidate):
                        taken[index] += 1
                        progressed = True
                        break
                    if len(selected) >= max_total:
                        return
            if not progressed:
                return

    pointers = [0] * len(ranked)
    pull(lambda index: min(min_per_group, len(ranked[index])))
    pull(lambda index: len(ranked[index]))
    return selected


def balance(
    groups: Sequence[Sequence[Mapping[str, Any]]],
    *,
    named_companies: Container[str] = (),
    max_per_company: int = DEFAULT_MAX_PER_COMPANY,
    min_per_group: int = DEFAULT_MIN_PER_GROUP,
    max_total: int = DEFAULT_MAX_TOTAL,
    relevance_threshold: Optional[float] = None,
) -> tuple[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
    """Return the merged balanced list and the same hits grouped by question."""
    ranked = _ranked_candidates(groups, relevance_threshold)
    selected = _select(
        ranked,
        named_companies=named_companies,
        max_per_company=max_per_company,
        min_per_group=min_per_group,
        max_total=max_total,
    )
    balanced: List[List[Dict[str, Any]]] = [[] for _ in groups]
    for index, _, hit in selected:
        balanced[index].append(hit)
    return [hit for _, _, hit in selected], balanced


def balance_hits(
    groups: Sequence[Sequence[Mapping[str, Any]]],
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Merge per-question result lists into one balanced, de-duplicated list."""
    return balance(groups, **kwargs)[0]


def balance_groups(
    groups: Sequence[Sequence[Mapping[str, Any]]],
    **kwargs: Any,
) -> List[List[Dict[str, Any]]]:
    """Like `balance_hits`, but keep each selected hit under its sub-question."""
    return balance(groups, **kwargs)[1]


def _company_words(domain: str) -> Set[str]:
    labels = domain.lower().split(".")
    if len(labels) > 1:
        labels = labels[:-1]  # drop the TLD
    words = set()
    for label in labels:
        words.add(label.replace("-", " "))
        words.add(label.replace("-", ""))
    return {word for word in words if len(word) >= 4}


def companies_named_in(queries: Iterable[str], groups: Sequence[Sequence[Mapping[str, Any]]]) -> Set[str]:
    """Domains whose name appears as a word in the question, to lift their cap."""
    text = " ".join(queries).lower()
    companies = {_company(hit) for group in groups for hit in group if _company(hit)}
    return {
        company
        for company in companies
        if any(re.search(rf"\b{re.escape(word)}\b", text) for word in _company_words(company))
    }
