"""
Shared state and output types for the top-level research workflow graph.

``ResearchWorkflowState`` is the TypedDict that flows between every node in
the orchestration graph.  It is distinct from the per-agent state objects
(``ResearchAgentState``, etc.) — those are internal to each subgraph.

``WorkflowOutput`` is the structured result returned by ``ResearchWorkflow.run()``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from app.agents.writer.schemas import Report, ReportCitation


class ResearchWorkflowState(TypedDict):
    """Mutable state shared across all orchestration-graph nodes.

    Iteration bookkeeping
    ---------------------
    findings / verified_findings hold the *current* iteration only.
    all_findings accumulates verified findings across iterations (deduplicated)
    and is what the writer receives.  prior_summary is the compressed form of
    earlier iterations' findings that the critic and planner see instead of
    the raw text (see ``app.context.compression``).
    """

    query: str
    session_id: str
    mode: str
    iteration: int
    critique_suggestions: list[str]

    # Research outputs (current iteration)
    findings: list[dict[str, Any]]
    queries_executed: list[str]
    total_rag_results: int
    total_web_results: int

    # Accumulated across iterations
    all_findings: list[dict[str, Any]]
    sources: dict[str, str]
    tool_trace: list[dict[str, Any]]
    prior_summary: str
    context_stats: list[dict[str, Any]]

    # FactChecker outputs (current iteration)
    verified_findings: list[dict[str, Any]]
    factcheck_stats: dict[str, int]

    # Critic outputs
    quality_score: float
    critique: dict[str, Any] | None

    # Writer outputs
    report: dict[str, Any] | None
    citations: list[dict[str, Any]]

    # Citation guardrail
    citation_check: dict[str, Any] | None

    # Control
    status: Literal[
        "researching", "fact_checking", "critiquing", "writing", "checking", "complete", "failed"
    ]  # "writing" is also used as a skip-to-write signal from the research fallback
    error: str | None
    started_at: str
    completed_at: str | None


class WorkflowOutput(BaseModel):
    """Structured result returned by ``ResearchWorkflow.run()``."""

    session_id: str
    query: str
    report: Report
    citations: list[ReportCitation]
    queries_executed: list[str]
    total_rag_results: int
    total_web_results: int
    quality_score: float
    iterations_completed: int
    started_at: str
    completed_at: str
    # Observability / evaluation extras
    sources: dict[str, str] = Field(default_factory=dict)
    citation_check: dict[str, Any] | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    context_stats: list[dict[str, Any]] = Field(default_factory=list)
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
    factcheck_stats: dict[str, int] = Field(default_factory=dict)
    model_routing: dict[str, str] = Field(default_factory=dict)
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    findings_used: int = 0
