"""Agent models: guardrail score bounds, source items, grading results."""

import pytest
from pydantic import ValidationError
from src.services.agents.models import GradingResult, GuardrailScoring, SourceItem


class TestGuardrailScoring:
    def test_valid_scoring(self):
        scoring = GuardrailScoring(score=75, reason="Engineering question about inference")

        assert scoring.score == 75

    def test_score_boundaries(self):
        assert GuardrailScoring(score=0, reason="off topic").score == 0
        assert GuardrailScoring(score=100, reason="clearly in scope").score == 100

    def test_invalid_score_too_low(self):
        with pytest.raises(ValidationError):
            GuardrailScoring(score=-1, reason="bad")

    def test_invalid_score_too_high(self):
        with pytest.raises(ValidationError):
            GuardrailScoring(score=101, reason="bad")


class TestSourceItem:
    def test_valid_source_item(self):
        source = SourceItem(
            title="Scaling inference",
            url="https://cerebras.ai/blog/a",
            source_domain="cerebras.ai",
            relevance_score=0.92,
        )

        assert source.url == "https://cerebras.ai/blog/a"

    def test_defaults(self):
        source = SourceItem(title="T", url="https://a.example/x")

        assert source.source_domain == ""
        assert source.relevance_score == 0.0

    def test_to_dict_conversion(self):
        source = SourceItem(
            title="T",
            url="https://a.example/x",
            source_domain="a.example",
            relevance_score=0.5,
        )

        assert source.to_dict() == {
            "title": "T",
            "url": "https://a.example/x",
            "source_domain": "a.example",
            "relevance_score": 0.5,
        }


class TestGradingResult:
    def test_valid_grading_result(self):
        result = GradingResult(document_id="c1", is_relevant=True, score=0.9, reasoning="high rerank")

        assert result.is_relevant is True

    def test_default_values(self):
        result = GradingResult(document_id="c1", is_relevant=False)

        assert result.score == 0.0
        assert result.reasoning == ""
