"""
LitReviewer MCP server — exposes the research agent to MCP clients
(Claude Desktop, Claude Code, Cursor, …).

Design: the MCP server is a thin client over the running LitReviewer API
(``LITREVIEWER_API_URL``, default ``http://localhost:8000/api/v1``).  It does
not load models or open database connections itself, so it starts instantly,
and every run it triggers is persisted, cost-tracked and visible in the web UI
exactly like a run started from the frontend.

Run
---
    # stdio (Claude Desktop / Cursor launch it as a subprocess)
    uv run python -m app.mcp_server

    # streamable HTTP (remote clients)
    uv run python -m app.mcp_server --http --port 8765

Tools
-----
research               start a review and wait for it (progress notifications)
start_research         start a review, return immediately with a session id
get_research_status    poll a session
get_report             full report as Markdown (with citation-check summary)
ask_report             follow-up question about one report
ask_knowledge_base     question across every past report and source
search_knowledge_base  raw hybrid search hits
get_run_usage          tokens, cost and latency per agent for a run
"""

from __future__ import annotations

import argparse
import asyncio
import os
from typing import Any, Literal

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver import Context

API_URL = os.environ.get("LITREVIEWER_API_URL", "http://localhost:8000/api/v1").rstrip("/")
_POLL_SECONDS = 5

server = MCPServer(
    name="litreviewer",
    title="LitReviewer",
    description="Multi-agent literature reviews with verified citations.",
    instructions=(
        "Use `research` for a complete literature review (takes several minutes), or "
        "`start_research` + `get_research_status` + `get_report` to run it asynchronously. "
        "Use `ask_report` for follow-up questions about a finished report and "
        "`ask_knowledge_base` / `search_knowledge_base` to query everything researched before."
    ),
)


async def _request(method: str, path: str, **kwargs: Any) -> Any:
    async with httpx.AsyncClient(base_url=API_URL, timeout=120) as client:
        try:
            response = await client.request(method, path, **kwargs)
        except httpx.ConnectError as exc:
            raise RuntimeError(
                f"Cannot reach the LitReviewer API at {API_URL}. Start the backend "
                "(uv run uvicorn app.main:app) or set LITREVIEWER_API_URL."
            ) from exc
        if response.status_code >= 400:
            raise RuntimeError(f"LitReviewer API {response.status_code}: {response.text[:500]}")
        return response.json() if response.content else None


def report_to_markdown(report: dict[str, Any]) -> str:
    """Render a ``ReportResponse`` JSON as Markdown."""
    content = report.get("content", {})
    lines = [f"# {report.get('title', 'Report')}", "", report.get("introduction", ""), ""]
    for section in content.get("body_sections", []):
        lines += [f"## {section['heading']}", "", section["body"], ""]
    lines += [
        "## Synthesis",
        "",
        content.get("synthesis", ""),
        "",
        "## Conclusion",
        "",
        content.get("conclusion", ""),
        "",
    ]
    if content.get("phd_annotations"):
        lines += ["## PhD annotations", ""]
        for key, value in content["phd_annotations"].items():
            lines += [f"### {key.replace('_', ' ').title()}", "", value, ""]
    lines += ["## References", ""]
    lines += [f"[{c['number']}] {c['source_url']}" for c in report.get("citations", [])]

    check = report.get("citation_check") or {}
    if check.get("checked"):
        lines += [
            "",
            "## Citation check",
            "",
            f"{check['checked']} cited claims checked ({check.get('method')}): "
            f"{check.get('supported', 0)} supported, {check.get('partial', 0)} partial, "
            f"{check.get('unsupported', 0)} unsupported "
            f"({check.get('unsupported_rate', 0):.0%} unsupported).",
        ]
        unsupported = [c for c in check.get("claims", []) if c.get("verdict") == "unsupported"]
        lines += [f"- ⚠ {c['sentence']} — {c.get('reason', '')}" for c in unsupported[:10]]
    usage = report.get("usage") or {}
    if usage:
        cost = usage.get("total_cost_usd")
        lines += [
            "",
            f"_Run cost: {f'${cost:.4f}' if cost is not None else 'n/a'} · "
            f"{usage.get('input_tokens', 0) + usage.get('output_tokens', 0):,} tokens · "
            f"{usage.get('wall_seconds', 0):.0f}s_",
        ]
    return "\n".join(lines)


@server.tool()
async def start_research(query: str, mode: Literal["general", "phd"] = "general") -> dict[str, Any]:
    """Start a literature review in the background. Returns the session id to poll.

    Args:
        query: The research question (10–2000 characters).
        mode: "general" (3–5k words) or "phd" (10–20k words with research-gap annotations).
    """
    return await _request("POST", "/research/start", json={"query": query, "mode": mode})


@server.tool()
async def get_research_status(session_id: str) -> dict[str, Any]:
    """Status of a research session: running | complete | failed, plus report_id when done."""
    return await _request("GET", f"/research/{session_id}")


@server.tool()
async def get_report(report_id: str) -> str:
    """Full report as Markdown, including references and the citation-check summary."""
    return report_to_markdown(await _request("GET", f"/reports/{report_id}"))


@server.tool()
async def research(
    query: str,
    ctx: Context,
    mode: Literal["general", "phd"] = "general",
    timeout_minutes: int = 30,
) -> str:
    """Run a complete literature review and return it as Markdown (takes several minutes).

    Args:
        query: The research question.
        mode: "general" or "phd".
        timeout_minutes: Give up waiting after this long (the run continues server-side).
    """
    started = await _request("POST", "/research/start", json={"query": query, "mode": mode})
    session_id = started["session_id"]
    await ctx.info(f"Research started: session {session_id}")
    max_polls = max(1, timeout_minutes * 60 // _POLL_SECONDS)
    for i in range(max_polls):
        status = await _request("GET", f"/research/{session_id}")
        if status["status"] == "complete":
            return report_to_markdown(await _request("GET", f"/reports/{status['report_id']}"))
        if status["status"] == "failed":
            raise RuntimeError(f"Research failed: {status.get('error')}")
        await ctx.report_progress(i, max_polls, "Agents researching, fact-checking and writing…")
        await asyncio.sleep(_POLL_SECONDS)
    return f"Still running after {timeout_minutes} min. Poll get_research_status('{session_id}')."


@server.tool()
async def ask_report(report_id: str, question: str) -> dict[str, Any]:
    """Ask a follow-up question about a finished report (answered from its sections and cited sources)."""
    return await _request("POST", f"/reports/{report_id}/ask", json={"question": question})


@server.tool()
async def ask_knowledge_base(question: str) -> dict[str, Any]:
    """Ask a question across every past report and every source fetched so far."""
    return await _request("POST", "/memory/ask", json={"question": question})


@server.tool()
async def search_knowledge_base(
    query: str, k: int = 8, mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
) -> dict[str, Any]:
    """Hybrid (BM25 + vector, reranked) search over stored sources and reports."""
    return await _request("GET", "/memory/search", params={"q": query, "k": k, "mode": mode})


@server.tool()
async def get_run_usage(session_id: str) -> dict[str, Any]:
    """Tokens, dollar cost and latency per agent, model routing and prompt versions for a run."""
    return await _request("GET", f"/research/{session_id}/usage")


def main() -> None:
    parser = argparse.ArgumentParser(description="LitReviewer MCP server")
    parser.add_argument(
        "--http", action="store_true", help="Serve streamable HTTP instead of stdio."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.http:
        server.run("streamable-http", host=args.host, port=args.port)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
