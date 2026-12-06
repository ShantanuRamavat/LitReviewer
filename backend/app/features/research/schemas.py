"""
Request / response schemas for the research API.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------


class StartResearchRequest(BaseModel):
    """Body for POST /research/start."""

    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="The research question.",
    )
    mode: str = Field(
        default="general",
        description="'general' for a standard literature review, 'phd' for PhD-level analysis.",
    )


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------


class ResearchSessionResponse(BaseModel):
    """Returned by GET /research/{session_id} and POST /research/start."""

    session_id: uuid.UUID
    query: str
    status: str
    report_id: uuid.UUID | None = None
    error: str | None = None
    created_at: datetime
    completed_at: datetime | None = None

    model_config = {"from_attributes": True}


class BodySectionResponse(BaseModel):
    heading: str
    body: str
    citation_numbers: list[int]


class PhDAnnotationsResponse(BaseModel):
    state_of_art_analysis: str
    future_possibilities: str
    topic_overlap_and_inform: str
    novelty_assessment: str
    current_researchers: str


class ReportContentResponse(BaseModel):
    body_sections: list[BodySectionResponse]
    synthesis: str
    conclusion: str
    phd_annotations: PhDAnnotationsResponse | None = None


class CitationResponse(BaseModel):
    number: int
    source_url: str
    source_type: str


class ReportResponse(BaseModel):
    """Returned by GET /reports/{report_id}."""

    id: uuid.UUID
    session_id: uuid.UUID
    title: str
    introduction: str
    content: ReportContentResponse
    word_count: int
    quality_score: float | None = None
    citations: list[CitationResponse]
    created_at: datetime
    citation_check: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None

    model_config = {"from_attributes": True}


class AskRequest(BaseModel):
    """A follow-up question about a report, or about everything in memory."""

    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=6, ge=1, le=20, description="Passages to retrieve.")


class AnswerSource(BaseModel):
    number: int
    source_url: str
    title: str
    doc_type: str
    score: float
    cited: bool
    snippet: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list[AnswerSource]
    model: str
    prompt_version: str


class MemoryHit(BaseModel):
    text: str
    source_url: str
    title: str
    doc_type: str
    score: float
    rerank_score: float | None = None


class MemorySearchResponse(BaseModel):
    query: str
    mode: str
    reranked: bool
    hits: list[MemoryHit]


class SessionUsageResponse(BaseModel):
    session_id: uuid.UUID
    status: str
    metadata: dict[str, Any]


class HistoryItemResponse(BaseModel):
    """One item in the GET /history list."""

    session_id: uuid.UUID
    query: str
    status: str
    report_id: uuid.UUID | None = None
    created_at: datetime
    completed_at: datetime | None = None

    model_config = {"from_attributes": True}


class HistoryResponse(BaseModel):
    items: list[HistoryItemResponse]
    total: int
    page: int
    limit: int
