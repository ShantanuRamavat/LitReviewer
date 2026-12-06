"""
Orchestration-graph node factories for the research workflow.

Each factory receives a pre-compiled agent instance and returns an async node
function that closes over it.  This pattern:
- Pays agent compilation cost once at ResearchWorkflow.__init__().
- Makes agents injectable in tests (pass a mock agent to the factory).
- Keeps node functions pure — no module-level singletons.

Every node runs inside ``agent_span(<agent>)`` so wall-clock time and tool
calls are attributed per agent in the usage summary.

Retry policy
------------
All agent-call wrappers use tenacity (3 attempts, exponential backoff 5–30 s)
to handle transient LLM / network errors.

Error handling
--------------
All nodes catch exceptions and convert them to status="failed" state updates.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from typing import Any

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.agents.critic.graph import CriticAgent
from app.agents.factchecker.graph import FactCheckerAgent
from app.agents.research.graph import ResearchAgent
from app.agents.writer.graph import WriterAgent
from app.config import get_settings
from app.context.compression import compress_findings, count_tokens, format_findings_raw
from app.core.exceptions import AgentExecutionError
from app.graph.state import ResearchWorkflowState
from app.observability.usage import agent_span

logger = logging.getLogger(__name__)

NodeFn = Callable[
    [ResearchWorkflowState],
    Coroutine[Any, Any, dict[str, Any]],
]

_RETRY_KWARGS = dict(
    retry=retry_if_exception_type(AgentExecutionError),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=5, max=30),
    reraise=True,
)


def _finding_key(f: dict[str, Any]) -> tuple[str, str]:
    return (str(f.get("source_url", "")).rstrip("/"), str(f.get("text", ""))[:120].lower())


def merge_findings(existing: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Append ``new`` findings that are not already present (by source + text)."""
    seen = {_finding_key(f) for f in existing}
    merged = list(existing)
    for f in new:
        if _finding_key(f) not in seen:
            seen.add(_finding_key(f))
            merged.append(f)
    return merged


# ---------------------------------------------------------------------------
# Research node
# ---------------------------------------------------------------------------


def make_research_node(agent: ResearchAgent) -> NodeFn:
    """Return a LangGraph node that runs the Research Agent."""

    @retry(**_RETRY_KWARGS)
    async def _run(state: ResearchWorkflowState) -> Any:
        iteration = state.get("iteration", 0)
        return await agent.run(
            query=state["query"],
            session_id=state["session_id"],
            iteration=iteration,
            mode=state.get("mode", "general"),
            gap_hints=state.get("critique_suggestions", []) if iteration > 0 else [],
            prior_summary=state.get("prior_summary", "") if iteration > 0 else "",
        )

    async def research_node(state: ResearchWorkflowState) -> dict[str, Any]:
        iteration = state.get("iteration", 0)
        logger.info("Workflow: research starting.", extra={"session_id": state["session_id"], "iteration": iteration})

        try:
            async with agent_span("research"):
                output = await _run(state)

            trace = [{**t, "iteration": iteration} for t in output.tool_trace]
            return {
                "findings": [f.model_dump() for f in output.findings],
                "queries_executed": state.get("queries_executed", []) + output.queries_executed,
                "total_rag_results": state.get("total_rag_results", 0) + output.total_rag_results,
                "total_web_results": state.get("total_web_results", 0) + output.total_web_results,
                "sources": {**state.get("sources", {}), **output.sources},
                "tool_trace": state.get("tool_trace", []) + trace,
                "status": "fact_checking",
            }

        except Exception as exc:
            detail = exc.detail if isinstance(exc, AgentExecutionError) else str(exc)
            logger.error("Workflow: research failed: %s", detail, extra={"session_id": state["session_id"]})
            # On loop iterations we already have verified findings — write with those.
            if iteration > 0 and state.get("all_findings"):
                logger.warning("Workflow: research loop failed; writing with prior findings.")
                return {"status": "writing"}
            return {"status": "failed", "error": f"Research phase failed: {detail}"}

    research_node.__name__ = "research_node"
    return research_node


# ---------------------------------------------------------------------------
# FactChecker node
# ---------------------------------------------------------------------------


def make_factcheck_node(agent: FactCheckerAgent) -> NodeFn:
    """Return a LangGraph node that runs the FactChecker Agent (or passes through)."""

    @retry(**_RETRY_KWARGS)
    async def _run(query: str, session_id: str, findings: list[Any]) -> Any:
        return await agent.run(query=query, session_id=session_id, findings=findings)

    async def factcheck_node(state: ResearchWorkflowState) -> dict[str, Any]:
        findings = state["findings"]
        if not get_settings().enable_factchecker:
            verified = [
                {**f, "verified": True, "confidence": 0.5, "verification_note": "Fact-checking disabled."}
                for f in findings
            ]
            return {
                "verified_findings": verified,
                "all_findings": merge_findings(state.get("all_findings", []), verified),
                "factcheck_stats": {"enabled": 0, "total": len(verified), "disputed": 0},
                "status": "critiquing",
            }

        try:
            async with agent_span("factchecker"):
                output = await _run(state["query"], state["session_id"], findings)
            verified = [f.model_dump() for f in output.verified_findings]
            logger.info(
                "Workflow: fact-checking complete.",
                extra={
                    "session_id": state["session_id"],
                    "total": output.total_input,
                    "verified": output.total_verified,
                    "uncertain": output.total_uncertain,
                    "disputed": output.total_disputed,
                },
            )
            prev = state.get("factcheck_stats") or {}
            return {
                "verified_findings": verified,
                "all_findings": merge_findings(state.get("all_findings", []), verified),
                "factcheck_stats": {
                    "enabled": 1,
                    "total": prev.get("total", 0) + output.total_input,
                    "disputed": prev.get("disputed", 0) + output.total_disputed,
                    "uncertain": prev.get("uncertain", 0) + output.total_uncertain,
                },
                "status": "critiquing",
            }
        except Exception as exc:
            detail = exc.detail if isinstance(exc, AgentExecutionError) else str(exc)
            logger.error("Workflow: fact-checking failed: %s", detail, extra={"session_id": state["session_id"]})
            return {"status": "failed", "error": f"FactCheck phase failed: {detail}"}

    factcheck_node.__name__ = "factcheck_node"
    return factcheck_node


# ---------------------------------------------------------------------------
# Critique node
# ---------------------------------------------------------------------------


def make_critique_node(agent: CriticAgent) -> NodeFn:
    """Return a LangGraph node that runs the Critic Agent.

    With compression on, the critic sees this iteration's findings in full plus
    a compressed summary of earlier iterations; with it off, every finding raw.
    """

    @retry(**_RETRY_KWARGS)
    async def _run(state: ResearchWorkflowState, findings: list[Any], prior_summary: str) -> Any:
        return await agent.run(
            query=state["query"],
            session_id=state["session_id"],
            verified_findings=findings,
            iteration=state.get("iteration", 0),
            prior_summary=prior_summary,
        )

    async def critique_node(state: ResearchWorkflowState) -> dict[str, Any]:
        iteration = state.get("iteration", 0)
        method = get_settings().context_compression
        current = state["verified_findings"]
        all_findings = state.get("all_findings", [])

        if method == "off" or iteration == 0:
            findings, prior = (all_findings or current), ""
        else:
            findings, prior = current, state.get("prior_summary", "")

        raw_tokens = count_tokens(format_findings_raw(all_findings or current))
        sent_tokens = count_tokens(format_findings_raw(findings)) + (count_tokens(prior) if prior else 0)
        stats = {
            "iteration": iteration, "consumer": "critic", "method": method,
            "raw_tokens": raw_tokens, "sent_tokens": sent_tokens,
        }

        try:
            async with agent_span("critic"):
                output = await _run(state, findings, prior)
            return {
                "quality_score": output.quality_score,
                "critique": output.critique.model_dump(),
                "critique_suggestions": output.suggestions,
                "context_stats": state.get("context_stats", []) + [stats],
                "status": "critiquing",  # routing decides next step
            }
        except Exception as exc:
            detail = exc.detail if isinstance(exc, AgentExecutionError) else str(exc)
            logger.error("Workflow: critique failed: %s", detail, extra={"session_id": state["session_id"]})
            return {"status": "failed", "error": f"Critique phase failed: {detail}"}

    critique_node.__name__ = "critique_node"
    return critique_node


async def prepare_next_iteration(state: ResearchWorkflowState) -> dict[str, Any]:
    """Loop step: bump the counter and compress everything found so far.

    The compressed summary is what the next planner and critic see instead of
    the raw findings list.
    """
    method = get_settings().context_compression
    async with agent_span("context"):
        result = await compress_findings(state.get("all_findings", []), method)
    return {
        "iteration": state.get("iteration", 0) + 1,
        "prior_summary": result.text,
        "context_stats": state.get("context_stats", []) + [
            {
                "iteration": state.get("iteration", 0) + 1, "consumer": "planner", "method": result.method,
                "raw_tokens": result.raw_tokens, "sent_tokens": result.compressed_tokens,
            }
        ],
    }


# ---------------------------------------------------------------------------
# Write node
# ---------------------------------------------------------------------------


def select_findings_for_writing(state: ResearchWorkflowState) -> list[dict[str, Any]]:
    """All iterations' findings, minus disputed ones when configured."""
    findings = state.get("all_findings") or state.get("verified_findings") or state["findings"]
    if get_settings().drop_disputed_findings:
        kept = [f for f in findings if f.get("verified", True)]
        if kept:  # never starve the writer entirely
            findings = kept
    return sorted(findings, key=lambda f: float(f.get("relevance_score", 0.0)), reverse=True)


def make_write_node(agent: WriterAgent) -> NodeFn:
    """Return a LangGraph node that runs the Writer Agent."""

    @retry(**_RETRY_KWARGS)
    async def _run(query: str, session_id: str, findings: list[Any], mode: str) -> Any:
        return await agent.run(query=query, session_id=session_id, findings=findings, mode=mode)

    async def write_node(state: ResearchWorkflowState) -> dict[str, Any]:
        findings = select_findings_for_writing(state)
        logger.info(
            "Workflow: writing starting.",
            extra={"session_id": state["session_id"], "num_findings": len(findings)},
        )
        try:
            async with agent_span("writer"):
                output = await _run(state["query"], state["session_id"], findings, state.get("mode", "general"))
            return {
                "report": output.report.model_dump(),
                "citations": [c.model_dump() for c in output.citations],
                "all_findings": findings,
                "status": "checking",
                "completed_at": datetime.now(UTC).isoformat(),
            }
        except Exception as exc:
            detail = exc.detail if isinstance(exc, AgentExecutionError) else str(exc)
            logger.error("Workflow: writing failed: %s", detail, extra={"session_id": state["session_id"]})
            return {"status": "failed", "error": f"Writing phase failed: {detail}"}

    write_node.__name__ = "write_node"
    return write_node


# ---------------------------------------------------------------------------
# Citation-check node (guardrail)
# ---------------------------------------------------------------------------


async def citation_check_node(state: ResearchWorkflowState) -> dict[str, Any]:
    """Verify each cited claim against its source; flag or remove unsupported ones.

    Never fails the workflow: a checker error is recorded and the report ships.
    """
    from app.guardrails.citations import check_citations, remove_unsupported  # noqa: PLC0415

    settings = get_settings()
    if not settings.citation_check_enabled or not state.get("report"):
        return {"status": "complete"}
    try:
        async with agent_span("citation_checker"):
            result = await check_citations(
                state["report"], state.get("citations", []), state.get("sources", {}),
                method=settings.citation_check_method,
            )
        report = state["report"]
        if settings.citation_guardrail_action == "remove":
            report = remove_unsupported(report, result)
        return {"citation_check": result.to_dict(), "report": report, "status": "complete"}
    except Exception as exc:
        logger.warning("Citation check failed (report kept): %s", exc, exc_info=True)
        return {"citation_check": {"error": str(exc)}, "status": "complete"}


# ---------------------------------------------------------------------------
# Edge routing helpers
# ---------------------------------------------------------------------------


def route_on_status(state: ResearchWorkflowState) -> str:
    """Return 'continue', 'skip_to_write', or 'failed' based on the current status."""
    status = state.get("status")
    if status == "failed":
        return "failed"
    if status == "writing":
        return "skip_to_write"
    return "continue"


def route_after_critique(state: ResearchWorkflowState) -> str:
    """Loop back to research while quality < threshold and iterations remain."""
    if state.get("status") == "failed":
        return "failed"

    quality_score = state.get("quality_score", 1.0)
    iteration = state.get("iteration", 0)
    settings = get_settings()

    if quality_score < settings.min_quality_score and iteration < settings.max_iterations - 1:
        logger.info(
            "Workflow: quality insufficient — looping. iteration=%d quality=%.2f threshold=%.2f",
            iteration, quality_score, settings.min_quality_score,
        )
        return "loop"

    logger.info("Workflow: proceeding to write. iteration=%d quality=%.2f", iteration, quality_score)
    return "continue"
