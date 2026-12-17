from typing import Any, Dict

from pydantic import BaseModel, Field


class GuardrailScoring(BaseModel):
    """Scoring result of a user query for guardrail validation.

    :param score: Relevance score between 0 and 100
    :param reason: Brief explanation for the score
    """

    score: int = Field(ge=0, le=100, description="Relevance score between 0 and 100")
    reason: str = Field(description="Brief reason for the score")


class SourceItem(BaseModel):
    """One cited source: a stored document URL from the knowledge base.

    :param title: Document title
    :param url: Stored document URL (the only place citation links come from)
    :param source_domain: Site the document belongs to
    :param relevance_score: Best rerank score among the chunks from this source
    """

    title: str = Field(default="", description="Document title")
    url: str = Field(description="Stored document URL")
    source_domain: str = Field(default="", description="Site the document belongs to")
    relevance_score: float = Field(default=0.0, description="Best rerank score from this source")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "title": self.title,
            "url": self.url,
            "source_domain": self.source_domain,
            "relevance_score": self.relevance_score,
        }


class GradingResult(BaseModel):
    """Result of grading one retrieved chunk.

    :param document_id: Identifier for the graded chunk
    :param is_relevant: Whether the chunk passed the rerank threshold
    :param score: Rerank (or RRF, when degraded) score
    :param reasoning: Explanation for the grade
    """

    document_id: str = Field(description="Document identifier")
    is_relevant: bool = Field(description="Relevance flag")
    score: float = Field(default=0.0, description="Relevance score")
    reasoning: str = Field(default="", description="Grading reasoning")
