"""
LangGraph node functions for the Research Agent.

Node execution order:
    plan_node → gather_node → synthesize_node

gather_node has two strategies:

- **tool_calling** (default, ``RESEARCH_TOOL_CALLING=true``): the
  ``tool_agent`` model is bound to the ``search_knowledge_base`` and
  ``web_search`` tools (JSON-schema function calling) and decides, per planned
  query, whether memory is enough or the web is needed.  Bounded by
  ``research_max_tool_rounds``.
- **deterministic** (fallback): for each planned query, recall from memory;
  web-search only the queries memory does not cover.  Used when tool calling
  is disabled, the provider fails at tool calling, or the loop gathers nothing.

Either way, new web results are written to memory in the background.

Failure model:
    - plan_node / synthesize_node → hard fail: status="failed"
    - gather_node                 → never fails; may return zero results
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agents.base import ainvoke_with_retry
from app.agents.research.schemas import FindingList, ResearchAgentState, ResearchPlan
from app.config import get_settings
from app.guardrails.sanitize import UNTRUSTED_CONTENT_NOTICE, wrap_untrusted
from app.llm.registry import get_model_for_role
from app.prompts import get_prompt
from app.rag.memory import recall, remember_web_results_background
from app.tools.registry import RESEARCH_TOOLS, TOOLS_BY_NAME
from app.tools.web_search import web_search

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Node 1 — Planner
# ---------------------------------------------------------------------------


async def plan_node(state: ResearchAgentState) -> dict[str, Any]:
    """Break the query into targeted search queries (``planner`` role)."""
    logger.info("ResearchAgent: planning.", extra={"session_id": state["session_id"]})

    try:
        mode = state.get("mode", "general")
        year = datetime.now(UTC).year
        prompt = get_prompt("research/planner_phd" if mode == "phd" else "research/planner")
        model = get_model_for_role("planner").with_structured_output(ResearchPlan)

        human = f"Research query: {state['query']}"
        if state.get("prior_summary"):
            human += (
                "\n\nAlready established by earlier research iterations (do not re-search these):\n"
                f"{state['prior_summary']}"
            )
        if state.get("gap_hints"):
            human += "\n\nFocus the new queries on these gaps:\n" + "\n".join(
                f"- {g}" for g in state["gap_hints"][:4]
            )

        plan: ResearchPlan = await ainvoke_with_retry(
            model,
            [
                {"role": "system", "content": prompt.render(current_year=year, last_year=year - 1)},
                {"role": "human", "content": human},
            ],
        )
        logger.info(
            "ResearchAgent: plan ready.",
            extra={"session_id": state["session_id"], "num_queries": len(plan.queries)},
        )
        return {"research_plan": plan.queries, "status": "gathering"}

    except Exception as exc:
        logger.error("ResearchAgent: planning failed.", extra={"error": str(exc)})
        return {"status": "failed", "error": f"Planning failed: {exc}"}


# ---------------------------------------------------------------------------
# Node 2 — Gather (memory first, web when needed)
# ---------------------------------------------------------------------------


async def gather_node(state: ResearchAgentState) -> dict[str, Any]:
    settings = get_settings()
    result: dict[str, Any] | None = None

    if settings.research_tool_calling:
        try:
            result = await _gather_with_tools(state)
            if not (result["rag_results"] or result["web_results"]):
                logger.warning("ResearchAgent: tool loop gathered nothing; using deterministic gather.")
                result = None
        except Exception as exc:
            logger.warning(
                "ResearchAgent: tool-calling gather failed; using deterministic gather. error=%s", exc
            )
            result = None

    if result is None:
        result = await _gather_deterministic(state)

    result["web_results"] = _dedupe_by_url(result["web_results"])
    result["rag_results"] = _dedupe_by_text(result["rag_results"])
    remember_web_results_background(result["web_results"], state["session_id"])

    logger.info(
        "ResearchAgent: gather complete.",
        extra={
            "session_id": state["session_id"],
            "method": result["gather_method"],
            "rag": len(result["rag_results"]),
            "web": len(result["web_results"]),
            "tool_calls": len(result["tool_trace"]),
        },
    )
    return {**result, "status": "synthesizing"}


async def _gather_with_tools(state: ResearchAgentState) -> dict[str, Any]:
    """Native function-calling loop: the model decides which tools to call."""
    settings = get_settings()
    model = get_model_for_role("tool_agent").bind_tools(RESEARCH_TOOLS)
    plan_text = "\n".join(f"{i}. {q}" for i, q in enumerate(state["research_plan"], start=1))
    messages: list[Any] = [
        SystemMessage(content=get_prompt("research/tool_agent").text),
        HumanMessage(content=f"Research topic: {state['query']}\n\nPlanned queries:\n{plan_text}"),
    ]
    rag: list[dict[str, Any]] = []
    web: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []

    for round_no in range(settings.research_max_tool_rounds):
        ai: AIMessage = await ainvoke_with_retry(model, messages)
        messages.append(ai)
        if not ai.tool_calls:
            break

        async def _call(call: dict[str, Any]) -> ToolMessage:
            tool = TOOLS_BY_NAME.get(call["name"])
            if tool is None:
                return ToolMessage(content=f"Unknown tool {call['name']!r}.", tool_call_id=call["id"])
            return await tool.ainvoke({**call, "type": "tool_call"})

        tool_messages = await asyncio.gather(*[_call(c) for c in ai.tool_calls])
        for msg in tool_messages:
            messages.append(msg)
            artifact = getattr(msg, "artifact", None) or {}
            rows = artifact.get("results", [])
            (rag if artifact.get("tool") == "search_knowledge_base" else web).extend(rows)
            if artifact:
                trace.append(
                    {
                        "round": round_no,
                        "tool": artifact.get("tool"),
                        "query": artifact.get("query"),
                        "hits": len(rows),
                        "covered": artifact.get("covered"),
                    }
                )

    return {
        "rag_results": rag,
        "web_results": web,
        "tool_trace": trace,
        "gather_method": "tool_calling",
    }


async def _gather_deterministic(state: ResearchAgentState) -> dict[str, Any]:
    """Recall every planned query; web-search only those memory does not cover."""
    queries = state["research_plan"]
    recalls = await asyncio.gather(*[_safe_recall(q) for q in queries])

    rag: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    uncovered: list[str] = []
    for q, rec in zip(queries, recalls, strict=True):
        trace.append({"round": 0, "tool": "search_knowledge_base", "query": q, "hits": len(rec.hits), "covered": rec.covered})
        rag.extend(
            {"text": h.text, "source_url": h.source_url, "title": h.title, "score": h.score,
             "source_type": "rag", "doc_type": h.doc_type, "query_used": q}
            for h in rec.hits
        )
        if not rec.covered:
            uncovered.append(q)

    async def _search(q: str) -> list[dict[str, Any]]:
        hits = await web_search(q)
        return [
            {"text": h.content, "source_url": h.url, "title": h.title, "score": h.score,
             "source_type": "web", "query_used": q, "injection_flags": h.injection_flags}
            for h in hits
        ]

    batches = await asyncio.gather(*[_search(q) for q in uncovered])
    web = [r for batch in batches for r in batch]
    trace += [{"round": 0, "tool": "web_search", "query": q, "hits": len(b), "covered": None} for q, b in zip(uncovered, batches, strict=True)]
    return {"rag_results": rag, "web_results": web, "tool_trace": trace, "gather_method": "deterministic"}


async def _safe_recall(query: str):  # type: ignore[no-untyped-def]
    from app.rag.memory import RecallResult  # noqa: PLC0415

    try:
        return await recall(query)
    except Exception as exc:
        logger.warning("Memory recall failed; treating as empty.", extra={"query": query, "error": str(exc)})
        return RecallResult(query=query)


# ---------------------------------------------------------------------------
# Node 3 — Synthesizer
# ---------------------------------------------------------------------------


async def synthesize_node(state: ResearchAgentState) -> dict[str, Any]:
    """Extract structured findings from gathered sources (``synthesizer`` role)."""
    all_results = _rank_for_synthesis(state["rag_results"], state["web_results"])
    sources = _build_source_texts(all_results)

    if not all_results:
        logger.warning("ResearchAgent: nothing to synthesize.", extra={"session_id": state["session_id"]})
        return {"findings": [], "sources": sources, "status": "complete"}

    try:
        prompt = get_prompt("research/synthesizer")
        model = get_model_for_role("synthesizer").with_structured_output(FindingList)
        output: FindingList = await ainvoke_with_retry(
            model,
            [
                {"role": "system", "content": f"{prompt.text}\n\n{UNTRUSTED_CONTENT_NOTICE}"},
                {
                    "role": "human",
                    "content": (
                        f"Original query: {state['query']}\n\n"
                        f"Search results:\n{_format_results_for_prompt(all_results)}"
                    ),
                },
            ],
        )
        findings = sorted(output.findings, key=lambda f: f.relevance_score, reverse=True)
        # A finding may only cite a source that was actually retrieved.
        known = {u.rstrip("/") for u in sources}
        findings = [f for f in findings if f.source_url.rstrip("/") in known]
        logger.info("ResearchAgent: synthesis complete.", extra={"findings": len(findings)})
        return {"findings": findings, "sources": sources, "status": "complete"}

    except Exception as exc:
        logger.error("ResearchAgent: synthesis failed.", extra={"error": str(exc)})
        return {"status": "failed", "error": f"Synthesis failed: {exc}"}


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


_MAX_RESULTS_FOR_SYNTHESIS = 40  # cap total results sent to synthesizer
_MAX_CHARS_PER_RESULT = 400      # ~100 tokens per result; 40 results ≈ 4,000 tokens
_MAX_SOURCE_CHARS = 4000         # per-URL text kept for citation checking


def _rank_for_synthesis(rag: list[dict[str, Any]], web: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Interleave memory and web results so neither crowds the other out of the cap."""
    rag_sorted = sorted(rag, key=lambda r: r.get("score", 0.0), reverse=True)
    web_sorted = sorted(web, key=lambda r: r.get("score", 0.0), reverse=True)
    merged: list[dict[str, Any]] = []
    for i in range(max(len(rag_sorted), len(web_sorted))):
        if i < len(rag_sorted):
            merged.append(rag_sorted[i])
        if i < len(web_sorted):
            merged.append(web_sorted[i])
    return merged[:_MAX_RESULTS_FOR_SYNTHESIS]


def _build_source_texts(results: list[dict[str, Any]]) -> dict[str, str]:
    sources: dict[str, str] = {}
    for r in results:
        url = str(r.get("source_url", ""))
        text = str(r.get("text", ""))
        if not url or not text:
            continue
        existing = sources.get(url, "")
        if text not in existing and len(existing) < _MAX_SOURCE_CHARS:
            sources[url] = (existing + "\n\n" + text).strip()[:_MAX_SOURCE_CHARS]
    return sources


def _dedupe_by_url(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in sorted(results, key=lambda x: x.get("score", 0.0), reverse=True):
        url = r.get("source_url", "")
        if url and url not in seen:
            seen.add(url)
            out.append(r)
    return out


def _dedupe_by_text(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in sorted(results, key=lambda x: x.get("score", 0.0), reverse=True):
        key = str(r.get("text", ""))[:200]
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _format_results_for_prompt(results: list[dict[str, Any]]) -> str:
    """Render results as ``<source>``-wrapped blocks (untrusted-content boundary)."""
    blocks = []
    for i, r in enumerate(results, start=1):
        label = "rag" if r.get("source_type") == "rag" else "web"
        text = f"({label}) {r.get('title', '')}\n{str(r.get('text', ''))[:_MAX_CHARS_PER_RESULT]}"
        blocks.append(wrap_untrusted(text, str(r.get("source_url", "")), i))
    return "\n\n".join(blocks)
