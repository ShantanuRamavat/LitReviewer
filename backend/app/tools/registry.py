"""
Function-calling tools exposed to agents.

Each tool is a LangChain ``StructuredTool`` with a Pydantic argument schema,
so ``model.bind_tools([...])`` sends a JSON Schema to the provider (OpenAI
``tools``, Anthropic ``tool_use``, Groq/Gemini function calling) and the model
decides when to call it.

Tools use ``response_format="content_and_artifact"``:
- ``content``  — a short, sanitised text summary the *model* reads (top hits,
  truncated snippets, a coverage verdict).  Keeping this small is deliberate
  context engineering: the model needs enough to decide, not every page.
- ``artifact`` — the full structured results, kept out of the prompt and
  collected by the calling node for synthesis.

``tool_schemas()`` returns the raw JSON Schemas (used in docs and by the MCP
server so both surfaces describe the same tools).
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.config import get_settings
from app.guardrails.sanitize import wrap_untrusted
from app.rag.memory import recall
from app.tools.web_search import web_search

_SNIPPET_CHARS = 280
_MAX_HITS_SHOWN = 5


class KnowledgeBaseArgs(BaseModel):
    query: str = Field(description="Focused search query, under 15 words.")
    k: int = Field(default=8, ge=1, le=20, description="Number of passages to retrieve.")


class WebSearchArgs(BaseModel):
    query: str = Field(description="Search-engine query, under 15 words. Prefer academic terms.")
    max_results: int = Field(default=8, ge=1, le=20, description="Maximum number of results.")


async def _search_knowledge_base(query: str, k: int = 8) -> tuple[str, dict[str, Any]]:
    result = await recall(query, k=k)
    verdict = (
        "SUFFICIENT — no web search needed"
        if result.covered
        else "INSUFFICIENT — consider web_search"
    )
    lines = [
        f"Knowledge base: {len(result.hits)} passages, {result.strong_hits} strong matches. Coverage: {verdict}."
    ]
    for i, h in enumerate(result.hits[:_MAX_HITS_SHOWN], start=1):
        lines.append(
            wrap_untrusted(f"{h.title}\n{h.text[:_SNIPPET_CHARS]}", h.source_url, f"kb{i}")
            + f"  (score {h.score:.2f})"
        )
    rows = [
        {
            "text": h.text,
            "source_url": h.source_url,
            "title": h.title,
            "score": h.score,
            "source_type": "rag",
            "doc_type": h.doc_type,
            "query_used": query,
        }
        for h in result.hits
    ]
    return "\n".join(lines), {
        "tool": "search_knowledge_base",
        "query": query,
        "covered": result.covered,
        "results": rows,
    }


async def _web_search(query: str, max_results: int = 8) -> tuple[str, dict[str, Any]]:
    settings = get_settings()
    hits = await web_search(query, settings=settings, max_results=max_results)
    lines = [f"Web search: {len(hits)} results."]
    for i, h in enumerate(hits[:_MAX_HITS_SHOWN], start=1):
        lines.append(wrap_untrusted(f"{h.title}\n{h.content[:_SNIPPET_CHARS]}", h.url, f"w{i}"))
    rows = [
        {
            "text": h.content,
            "source_url": h.url,
            "title": h.title,
            "score": h.score,
            "source_type": "web",
            "query_used": query,
            "injection_flags": h.injection_flags,
        }
        for h in hits
    ]
    return "\n".join(lines), {"tool": "web_search", "query": query, "results": rows}


search_knowledge_base_tool = StructuredTool.from_function(
    coroutine=_search_knowledge_base,
    name="search_knowledge_base",
    description=(
        "Search the platform's memory: sources fetched and reports written in earlier "
        "research sessions (hybrid BM25 + vector search, cross-encoder reranked). Free and "
        "fast — always try this before web_search. Returns a coverage verdict."
    ),
    args_schema=KnowledgeBaseArgs,
    response_format="content_and_artifact",
)

web_search_tool = StructuredTool.from_function(
    coroutine=_web_search,
    name="web_search",
    description=(
        "Live academic web search (Tavily). Costs money and takes seconds — use only when "
        "search_knowledge_base reports insufficient coverage for the query."
    ),
    args_schema=WebSearchArgs,
    response_format="content_and_artifact",
)

RESEARCH_TOOLS: list[StructuredTool] = [search_knowledge_base_tool, web_search_tool]
TOOLS_BY_NAME: dict[str, StructuredTool] = {t.name: t for t in RESEARCH_TOOLS}


def tool_schemas() -> list[dict[str, Any]]:
    """JSON Schemas of the research tools (OpenAI function-calling format)."""
    from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: PLC0415

    return [convert_to_openai_tool(t) for t in RESEARCH_TOOLS]
