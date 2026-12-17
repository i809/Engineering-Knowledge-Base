"""Cross-company balancing: caps, dedupe, per-question minimums, never padding."""

from src.services.search.balance import balance_groups, balance_hits, companies_named_in


def hit(id_, company, score=None, text=None):
    result = {
        "id": id_,
        "chunk_text": text or f"text {id_}",
        "title": f"title {id_}",
        "source_domain": company,
        "content_url": f"https://{company}/{id_}",
    }
    if score is not None:
        result["rerank_score"] = score
    return result


def test_dedupes_the_same_chunk_across_sub_questions():
    first = hit("a", "a.com", 0.9)
    second = hit("b", "b.com", 0.8)

    balanced = balance_hits([[first], [first, second]])

    assert [h["id"] for h in balanced] == ["a", "b"]


def test_keeps_two_results_per_sub_question_when_total_is_tight():
    groups = [
        [hit(f"a{i}", "a.com", 0.9 - i / 100) for i in range(5)],
        [hit(f"b{i}", "b.com", 0.8 - i / 100) for i in range(5)],
    ]

    balanced = balance_hits(groups, max_total=4)

    assert [h["id"] for h in balanced] == ["a0", "b0", "a1", "b1"]


def test_caps_results_per_company():
    groups = [[hit(f"a{i}", "a.com", 0.9 - i / 100) for i in range(5)]]

    balanced = balance_hits(groups)

    assert [h["id"] for h in balanced] == ["a0", "a1", "a2"]


def test_lifts_the_cap_for_a_company_named_in_the_question():
    groups = [[hit(f"a{i}", "a.com", 0.9 - i / 100) for i in range(5)]]

    balanced = balance_hits(groups, named_companies={"a.com"})

    assert [h["id"] for h in balanced] == ["a0", "a1", "a2", "a3", "a4"]


def test_total_never_exceeds_twelve_across_companies():
    groups = [
        [hit(f"{company}{i}", f"{company}.com", 0.9 - i / 100) for i in range(5)]
        for company in ("a", "b", "c", "d")
    ]

    balanced = balance_hits(groups)

    assert len(balanced) == 12
    assert {h["source_domain"] for h in balanced} == {"a.com", "b.com", "c.com", "d.com"}


def test_weak_hits_are_not_padded_in_to_reach_a_minimum():
    groups = [
        [hit("strong", "a.com", 0.9), hit("weak", "a.com", 0.2)],
        [hit("also-weak", "b.com", 0.1)],
    ]

    balanced = balance_hits(groups, relevance_threshold=0.3)

    assert [h["id"] for h in balanced] == ["strong"]


def test_degraded_hits_without_scores_are_kept():
    groups = [[hit("a", "a.com"), hit("b", "b.com")]]

    balanced = balance_hits(groups, relevance_threshold=0.3)

    assert [h["id"] for h in balanced] == ["a", "b"]


def test_does_not_pad_a_group_that_has_one_hit():
    balanced = balance_hits([[hit("only", "a.com", 0.9)]])

    assert [h["id"] for h in balanced] == ["only"]


def test_balance_groups_returns_the_selected_hits_per_question():
    groups = [
        [hit("a0", "a.com", 0.9), hit("a1", "a.com", 0.8)],
        [hit("b0", "b.com", 0.7)],
    ]

    balanced = balance_groups(groups)

    assert [[h["id"] for h in group] for group in balanced] == [["a0", "a1"], ["b0"]]


def test_detects_a_company_named_in_the_question():
    groups = [
        [hit("a", "cerebras.ai", 0.9)],
        [hit("b", "deepmind.google", 0.8)],
    ]

    assert companies_named_in(["How does Cerebras cut latency?"], groups) == {"cerebras.ai"}
    assert companies_named_in(["How do others cut latency?"], groups) == set()
