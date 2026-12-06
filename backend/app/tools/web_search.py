"""
Tavily web search tool.

Wraps the Tavily async client with:
- Structured ``WebSearchResult`` return type
- Result caching (Redis or in-process) keyed by query + parameters
- Prompt-injection sanitisation of every result before it reaches a model
- Cost / latency recording into the active ``UsageRecorder``
- Per-call retry (2 attempts, 1 s fixed wait) for transient network errors
- Graceful empty-list return on all failures so callers never crash
"""

import json
import logging
import time
from dataclasses import asdict, dataclass

from tavily import AsyncTavilyClient
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from app.cache import cache_get, cache_set, make_key
from app.config import Settings, get_settings
from app.guardrails.sanitize import sanitize_web_text
from app.llm.pricing import tool_cost
from app.observability.usage import record_tool

logger = logging.getLogger(__name__)

_SEARCH_DEPTH = "advanced"


@dataclass
class WebSearchResult:
    """A single result returned by the Tavily search API.

    Attributes:
        title: Page title.
        url: Canonical URL of the result.
        content: Extracted (and sanitised) text snippet from the page.
        score: Relevance score assigned by Tavily (0.0–1.0).
        injection_flags: Number of instruction-like segments removed.
    """

    title: str
    url: str
    content: str
    score: float
    injection_flags: int = 0


async def web_search(
    query: str,
    *,
    settings: Settings | None = None,
    max_results: int | None = None,
) -> list[WebSearchResult]:
    """Search the web using Tavily and return structured, sanitised results.

    On any error the function logs a warning and returns an empty list so
    callers (LangGraph nodes) can treat a failed search as zero results rather
    than an exception that aborts the graph.
    """
    if settings is None:
        settings = get_settings()
    n = max_results or settings.tavily_max_results

    if not settings.tavily_api_key.get_secret_value():
        logger.warning("Tavily API key not configured; skipping web search.")
        return []

    key = make_key("tavily", query.strip().lower(), str(n), _SEARCH_DEPTH)
    start = time.monotonic()
    cached = await cache_get(key)
    if cached is not None:
        results = [WebSearchResult(**r) for r in json.loads(cached)]
        record_tool("web_search", latency_s=time.monotonic() - start, cost_usd=0.0, cache_hit=True)
        return results

    try:
        raw = await _search_with_retry(query, n, settings)
    except Exception as exc:
        logger.warning(
            "Web search failed after retries; returning empty results.",
            extra={"query": query, "error": str(exc)},
        )
        return []

    results = [_sanitise(r, settings) for r in raw]
    record_tool(
        "web_search",
        latency_s=time.monotonic() - start,
        cost_usd=tool_cost(f"tavily:{_SEARCH_DEPTH}"),
    )
    await cache_set(key, json.dumps([asdict(r) for r in results]), settings.cache_search_ttl_seconds)
    return results


def _sanitise(result: WebSearchResult, settings: Settings) -> WebSearchResult:
    if not settings.sanitize_web_content:
        return result
    cleaned = sanitize_web_text(result.content)
    title = sanitize_web_text(result.title).text
    if cleaned.flagged:
        logger.warning(
            "Prompt-injection content removed from web result.",
            extra={"url": result.url, "removed": cleaned.removed[:5]},
        )
    return WebSearchResult(
        title=title,
        url=result.url,
        content=cleaned.text,
        score=result.score,
        injection_flags=len(cleaned.removed),
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(2),
    wait=wait_fixed(1),
    reraise=True,
)
async def _search_with_retry(query: str, max_results: int, settings: Settings) -> list[WebSearchResult]:
    """Execute one Tavily search with a single retry on failure."""
    client = AsyncTavilyClient(api_key=settings.tavily_api_key.get_secret_value())

    response = await client.search(
        query=query,
        max_results=max_results,
        search_depth=_SEARCH_DEPTH,
        include_answer=False,
    )

    results = [
        WebSearchResult(
            title=str(hit.get("title", "")),
            url=str(hit.get("url", "")),
            content=str(hit.get("content", "")),
            score=float(hit.get("score", 0.0)),
        )
        for hit in response.get("results", [])
    ]

    logger.debug("Web search complete.", extra={"query": query, "results": len(results)})
    return results
